import re
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime, timezone

from sqlalchemy import and_, func, not_, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import settings
from app.core.logging import logger
from app.db.models import DocumentChunkModel, DocumentModel
from app.intelligence.schemas import NavConcernCategory
from app.retrieval.embeddings import BaseEmbeddingService
from app.retrieval.schemas import (
    RerankerStrategy,
    RetrievalQuery,
    RetrievalResult,
    RetrievedEvidence,
)
from app.retrieval.entity_matching import (
    match_person_entity,
    names_conflict,
    detect_query_entities,
    get_first_and_last_names,
    KNOWN_GUESTS,
    GUEST_ALIASES,
)
from app.retrieval.latest_appearance import is_latest_appearance_query, newest_videos_across_channels
from app.retrieval.youtube_service import (
    YouTubeEpisode,
    YouTubePodcastService,
    YouTubeService,
    YouTubeVideoMetadata,
)


def extract_clean_episode_title(metadata: dict, heading_path: Optional[str] = None) -> Optional[str]:
    """Extract clean published episode title, avoiding generic 'Episode ##' placeholders."""
    title = metadata.get("title") or metadata.get("episode_title")
    if title and not re.match(r'^(?:Episode|EP|E)\s*[:#]?\s*\d+$', title.strip(), re.IGNORECASE):
        clean = re.sub(r'\s*\|\s*(?:E|Episode|EP)\s*[:#]?\s*\d+.*$', '', title, flags=re.IGNORECASE).strip()
        clean = re.sub(r'^(?:Episode|EP|E)\s*[:#]?\s*\d+\s*[:\-]\s*', '', clean, flags=re.IGNORECASE).strip()
        if clean:
            return clean

    if heading_path:
        clean_hp = re.sub(r'^(?:Podcast Episode Report:\s*|Website Entry\s*\d+:\s*)', '', heading_path, flags=re.IGNORECASE)
        segments = [s.strip() for s in clean_hp.split(">") if s.strip()]
        for seg in reversed(segments):
            if "|" in seg:
                parts = [p.strip() for p in seg.split("|")]
                cand = parts[0]
                cand = re.sub(r'^(?:Episode|EP|E)\s*[:#]?\s*\d+\s*[:\-]\s*', '', cand, flags=re.IGNORECASE).strip()
                cand = re.sub(r'^(?:Podcast Episode Report:\s*)', '', cand, flags=re.IGNORECASE).strip()
                if cand and not re.match(r'^(?:Episode|EP|E)\s*[:#]?\s*\d+$', cand, re.IGNORECASE):
                    return cand
            m = re.search(r'(?:Episode|EP|E)\s*[:#]?\s*\d+\s*[:\-]\s*([^|>]+)', seg, re.IGNORECASE)
            if m:
                cand = m.group(1).strip()
                if cand and not re.match(r'^(?:Episode|EP|E)\s*[:#]?\s*\d+$', cand, re.IGNORECASE):
                    return cand

    return title


class Retriever:
    """Retrieval engine for semantic search with metadata filtering."""

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: BaseEmbeddingService,
        youtube_service: Optional[YouTubePodcastService] = None
    ):
        self.session = session
        self.embedding_service = embedding_service
        self.youtube_service = youtube_service or YouTubePodcastService()
        self._last_hybrid_stats: Dict[str, Any] = {}

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """
        Execute retrieval with semantic search and metadata filtering.

        Args:
            query: RetrievalQuery with query text and filters

        Returns:
            RetrievalResult with ranked evidence list
        """
        # Generate query embedding
        query_embedding = await self.embedding_service.embed_text(query.query_text)
        await self.session.execute(
            text("SET LOCAL hnsw.iterative_scan = 'strict_order'")
        )

        evidence = await self._retrieve_evidence(query, query_embedding)

        retrieval_meta = {
            "top_k": query.top_k,
            "scope_used": {
                "global": query.scope.include_global,
                "shared": query.scope.include_shared,
                "persona": query.scope.include_persona,
                "persona_id": query.scope.persona_id
            },
            "source_type_filters": query.source_type_filters,
            "knowledge_base_filters": query.knowledge_base_filters,
            "matched_document_names": list(
                dict.fromkeys(e.document_name for e in evidence)
            ),
            "knowledge_base_fallback_used": False,
            "knowledge_base_fallback_reason": None,
            "minimum_similarity_score": query.min_score,
            "reranked": query.rerank or bool(self._last_hybrid_stats.get("hybrid_search_enabled")),
            "hybrid_search_enabled": bool(self._last_hybrid_stats.get("hybrid_search_enabled", False)),
            "vector_candidates": int(self._last_hybrid_stats.get("vector_candidates", 0)),
            "lexical_candidates": int(self._last_hybrid_stats.get("lexical_candidates", 0)),
            "rrf_k": self._last_hybrid_stats.get("rrf_k"),
        }

        for e in evidence:
            if e.metadata and e.metadata.get("ambiguous_episode_referent"):
                retrieval_meta["ambiguous_episode_referent"] = True
                retrieval_meta["ambiguous_episodes"] = e.metadata.get("ambiguous_episodes")
                break

        return RetrievalResult(
            query=query.query_text,
            evidence=evidence,
            total_found=len(evidence),
            retrieval_metadata=retrieval_meta
        )

    async def _retrieve_evidence(
        self,
        query: RetrievalQuery,
        query_embedding: List[float]
    ) -> List[RetrievedEvidence]:
        """Run metadata-aware authoritative lookups followed by filtered vector search."""
        authoritative: List[RetrievedEvidence] = []

        # 1. Exact episode number lookup (e.g. Episode 27, Episode 16, E27)
        ep_evidence = await self._lookup_exact_episode(query.query_text)
        if ep_evidence:
            if isinstance(ep_evidence, list):
                authoritative.extend(ep_evidence)
            else:
                authoritative.append(ep_evidence)

        # If exact episode query resolved to an unverified channel notice, return immediately
        if ep_evidence and not isinstance(ep_evidence, list) and ep_evidence.metadata.get("unverified_channel"):
            return [ep_evidence]

        # 2. Latest episode lookup (e.g. latest podcast, latest guest, recent show)
        latest_ep = await self._lookup_latest_episode(query.query_text)
        if latest_ep and not any(e.chunk_id == latest_ep.chunk_id for e in authoritative):
            authoritative.append(latest_ep)

        # If the user queried an unverified channel (e.g. CTNC), return the notice immediately
        # to prevent vector retrieval from injecting unrelated chunks from other channels
        if latest_ep and latest_ep.metadata.get("unverified_channel"):
            return [latest_ep]

        # 2a. Latest channel uploads lookup (e.g. latest videos uploaded to our channel, newest uploads)
        latest_uploads = await self._lookup_latest_uploads(query.query_text)
        for upload_ev in latest_uploads:
            if not any(e.chunk_id == upload_ev.chunk_id for e in authoritative):
                authoritative.append(upload_ev)

        # 2a-2. Latest appearance lookup: the newest video across BOTH official channels.
        # Explicit episode/podcast and "latest videos" questions keep their dedicated lookups above.
        latest_appearance = (
            await self._lookup_latest_appearance(
                query.query_text,
                intent_flagged=bool(getattr(query, "asks_latest_media", False)),
            )
            if latest_ep is None and not latest_uploads
            else None
        )
        if latest_appearance and not any(e.chunk_id == latest_appearance.chunk_id for e in authoritative):
            authoritative.append(latest_appearance)

        # 2b. Video statistics lookup (e.g. how many views does video X have)
        stats_ev = await self._lookup_video_stats(query.query_text)
        if stats_ev and not any(e.chunk_id == stats_ev.chunk_id for e in authoritative):
            authoritative.append(stats_ev)

        # 2c. Topic-based video search (e.g. show me videos about strategic alignment)
        topic_videos = await self._lookup_topic_videos(query.query_text)
        for t_ev in topic_videos:
            if not any(e.chunk_id == t_ev.chunk_id for e in authoritative):
                authoritative.append(t_ev)

        # 2d. Channels overview lookup (e.g. what are our YouTube channels, do we have two channels)
        channels_overview = await self._lookup_channels_overview(query.query_text)
        if channels_overview and not any(e.chunk_id == channels_overview.chunk_id for e in authoritative):
            authoritative.append(channels_overview)

        # 2e. Specific guest or person lookup (e.g. who is Olga, who is Olga V. Mack, check if she is on any episode)
        guest_evidence = await self._lookup_guest_or_person(query.query_text)
        for g_ev in guest_evidence:
            if not any(e.chunk_id == g_ev.chunk_id for e in authoritative):
                authoritative.append(g_ev)

        # 2f. Consolidated guest roster lookup (e.g. list all podcast guests, who has Nav interviewed)
        roster_ev = await self._lookup_guest_roster(query.query_text)
        if roster_ev and not any(e.chunk_id == roster_ev.chunk_id for e in authoritative):
            authoritative.append(roster_ev)

        # 3. Latest column lookup (e.g. latest column, most recent column, link to latest column)
        latest_col = await self._lookup_latest_column(query.query_text)
        if latest_col and not any(e.chunk_id == latest_col.chunk_id for e in authoritative):
            authoritative.append(latest_col)

        # 4. Latest blog post lookup (e.g. latest blog, recent article)
        latest_blog = await self._lookup_latest_blog(query.query_text)
        if latest_blog and not any(e.chunk_id == latest_blog.chunk_id for e in authoritative):
            authoritative.append(latest_blog)

        # 5. Authoritative webinar lookup (e.g. State of Strategic Maturity, Future of the C-Suite, live audit session)
        webinar_ev = await self._lookup_webinar(query.query_text)
        if webinar_ev and not any(e.chunk_id == webinar_ev.chunk_id for e in authoritative):
            authoritative.append(webinar_ev)

        # 5b. Authoritative assessment lookup (e.g. SMAF, where to take assessment, assessment link, pillars)
        assessment_ev = await self._lookup_assessment(query.query_text)
        if assessment_ev and not any(e.chunk_id == assessment_ev.chunk_id for e in authoritative):
            authoritative.append(assessment_ev)

        # 5c. Authoritative credibility and testimonials lookup (e.g. testimonials, endorsements, why not hire, negative feedback)
        testimonials_ev = await self._lookup_credibility_and_testimonials(
            query.query_text,
            nav_concern=query.nav_concern,
        )
        if testimonials_ev and not any(e.chunk_id == testimonials_ev.chunk_id for e in authoritative):
            authoritative.append(testimonials_ev)

        # 5d. Authoritative Nav Thethi profile and background lookup
        nav_profile_ev = await self._lookup_nav_profile_and_background(query.query_text)
        if nav_profile_ev and not any(e.chunk_id == nav_profile_ev.chunk_id for e in authoritative):
            authoritative.append(nav_profile_ev)

        # 5e. Authoritative TNT4 company lookup
        tnt4_ev = await self._lookup_tnt4_company(query.query_text)
        if tnt4_ev and not any(e.chunk_id == tnt4_ev.chunk_id for e in authoritative):
            authoritative.append(tnt4_ev)

        # 5f. Authoritative MATURITY Code framework lookup
        maturity_code_ev = await self._lookup_maturity_code(query.query_text)
        if maturity_code_ev and not any(e.chunk_id == maturity_code_ev.chunk_id for e in authoritative):
            authoritative.append(maturity_code_ev)

        # 5g. Authoritative AI Transformation and AI Yield Crisis lookup
        ai_trans_ev = await self._lookup_ai_transformation(query.query_text)
        if ai_trans_ev and not any(e.chunk_id == ai_trans_ev.chunk_id for e in authoritative):
            authoritative.append(ai_trans_ev)

        # 5h. Authoritative Transformation Failure Concepts and Attribution lookup
        failure_concepts_ev = await self._lookup_transformation_failure_concepts(query.query_text)
        if failure_concepts_ev and not any(e.chunk_id == failure_concepts_ev.chunk_id for e in authoritative):
            authoritative.append(failure_concepts_ev)

        # 6. Semantic vector search or Hybrid Search (pgvector + PostgreSQL FTS + RRF)
        hybrid_enabled = bool(getattr(settings, "HYBRID_SEARCH_ENABLED", False))
        pool_mult = int(getattr(settings, "HYBRID_CANDIDATE_POOL_MULTIPLIER", 4))
        min_pool = int(getattr(settings, "HYBRID_MIN_CANDIDATES", 20))
        candidate_limit = max(query.top_k * pool_mult, min_pool) if hybrid_enabled else max(query.top_k * 2, 10)

        vector_candidates = await self._search_vector(query, query_embedding, candidate_limit=candidate_limit)
        lexical_candidates: List[RetrievedEvidence] = []

        if hybrid_enabled:
            lexical_candidates = await self._search_lexical(query, query_embedding, candidate_limit=candidate_limit)
            rrf_k = int(getattr(settings, "HYBRID_RRF_K", 60))
            v_weight = float(getattr(settings, "HYBRID_VECTOR_WEIGHT", 1.0))
            l_weight = float(getattr(settings, "HYBRID_LEXICAL_WEIGHT", 1.0))
            self._last_hybrid_stats = {
                "hybrid_search_enabled": True,
                "vector_candidates": len(vector_candidates),
                "lexical_candidates": len(lexical_candidates),
                "rrf_k": rrf_k,
            }
            vector_evidence = self._fuse_rrf(
                vector_candidates,
                lexical_candidates,
                k=rrf_k,
                vector_weight=v_weight,
                lexical_weight=l_weight,
            )
            if query.min_score is not None:
                # Keep chunks meeting vector similarity floor OR strong lexical hits (rescues exact acronyms/episodes/names)
                vector_evidence = [
                    e for e in vector_evidence
                    if e.similarity_score >= query.min_score
                    or (
                        e.metadata.get("lexical_rank") is not None
                        and int(e.metadata["lexical_rank"]) <= max(query.top_k, 5)
                        and float(e.metadata.get("lexical_score") or 0.0) > 0.0
                    )
                ]
        else:
            self._last_hybrid_stats = {
                "hybrid_search_enabled": False,
                "vector_candidates": len(vector_candidates),
                "lexical_candidates": 0,
                "rrf_k": None,
            }
            vector_evidence = vector_candidates
            if query.rerank and len(vector_evidence) > 1:
                vector_evidence = self._rerank(vector_evidence, RerankerStrategy.RECIPROCAL_RANK_FUSION)
            if query.min_score is not None:
                vector_evidence = [e for e in vector_evidence if e.similarity_score >= query.min_score]

        # Category isolation: exclude unrelated media recognitions, press releases, or opposite categories
        import re
        is_blog_specific = latest_blog is not None or (
            bool(re.search(r'\b(?:blog|blogs)\b', query.query_text, re.IGNORECASE))
            and not bool(re.search(r'\b(?:media|recognition|press\s+release|news)\b', query.query_text, re.IGNORECASE))
        )
        is_column_specific = latest_col is not None or (
            bool(re.search(r'\b(?:column|columns)\b', query.query_text, re.IGNORECASE))
            and not bool(re.search(r'\b(?:media|recognition|press\s+release|news)\b', query.query_text, re.IGNORECASE))
        )
        is_podcast_specific = (latest_ep is not None or ep_evidence is not None) or (
            bool(re.search(r'\b(?:podcast|podcasts|podacsts?|episode|episodes|epsidodes?|epsiodes?|episdes?|eps?|ctmc|cmtc|tnt|tnts)\b', query.query_text, re.IGNORECASE))
            and not bool(re.search(r'\b(?:blog|blogs|column|columns|webinar|webinars)\b', query.query_text, re.IGNORECASE))
        )
        is_webinar_specific = (webinar_ev is not None) or (
            bool(re.search(r'\b(?:webinar|webinars)\b', query.query_text, re.IGNORECASE))
            and not bool(re.search(r'\b(?:podcast|podcasts|episode|episodes)\b', query.query_text, re.IGNORECASE))
        )

        if is_blog_specific:
            # Filter out non-blog content (media recognitions, press releases, columns) from vector evidence
            vector_evidence = [
                ve for ve in vector_evidence
                if not (
                    ve.metadata.get("content_kind") in ("column", "press_release", "media_recognition")
                    or "/media-recognitions/" in (ve.metadata.get("canonical_url") or "")
                    or "/press-releases/" in (ve.metadata.get("canonical_url") or "")
                    or "/in-the-news/" in (ve.metadata.get("canonical_url") or "")
                    or "/columns/" in (ve.metadata.get("canonical_url") or "")
                )
            ]
        elif is_column_specific:
            # Filter out non-column content (media recognitions, press releases, blogs) from vector evidence
            vector_evidence = [
                ve for ve in vector_evidence
                if not (
                    ve.metadata.get("content_kind") in ("blog_post", "press_release", "media_recognition")
                    or "/media-recognitions/" in (ve.metadata.get("canonical_url") or "")
                    or "/press-releases/" in (ve.metadata.get("canonical_url") or "")
                    or "/in-the-news/" in (ve.metadata.get("canonical_url") or "")
                    or "/blog/" in (ve.metadata.get("canonical_url") or "")
                )
            ]
        elif is_podcast_specific:
            # Filter out non-podcast content from vector evidence
            vector_evidence = [
                ve for ve in vector_evidence
                if ve.metadata.get("content_kind") == "podcast_episode"
                or "The Nav Thethi Show" in (ve.document_name or "")
                or "Podcasts" in (ve.document_name or "")
                or "The Nav Thethi Show" in (ve.section or "")
            ]

            # Enforce show identity constraints on vector evidence
            is_ctmc_query = bool(re.search(r'\b(?:ctmc|cmtc|ctm|maturity\s*code|cracking\s+the\s+maturity\s+code)\b', query.query_text, re.IGNORECASE))
            is_tnt_query = bool(re.search(r'\b(?:tnt|tnts|the\s+nav\s+thethi\s+show|nav\s+thethi\s+show|nav\s+thethi\s+podcast|nav(?:[\'’]s)?\s+(?:show|podcast))\b', query.query_text, re.IGNORECASE))
            is_exact_ep_query = bool(
                re.search(r'\b(?:episode|ep|e|number)\s*[:#]?\s*\d+\b', query.query_text, re.IGNORECASE)
                or re.search(r'^\s*E\s*\d+\b', query.query_text, re.IGNORECASE)
            )

            if is_ctmc_query:
                # Exclude TNT content when CTMC was explicitly requested
                vector_evidence = [
                    ve for ve in vector_evidence
                    if not (
                        "The Nav Thethi Show" in (ve.metadata.get("show_name") or "")
                        or "The Nav Thethi Show" in (ve.document_name or "")
                        or "The Nav Thethi Show" in (ve.section or "")
                        or "the-nav-thethi-show" in (ve.metadata.get("canonical_url") or "")
                    )
                ]
                # If an exact episode was requested for CTMC but not found, prevent vector fallback to any episode
                if is_exact_ep_query and not ep_evidence:
                    vector_evidence = [
                        ve for ve in vector_evidence
                        if ve.metadata.get("content_kind") != "podcast_episode"
                        and ve.metadata.get("episode_number") is None
                    ]
            elif is_tnt_query:
                # Exclude CTMC content when TNT was explicitly requested
                vector_evidence = [
                    ve for ve in vector_evidence
                    if not (
                        "Cracking the Maturity Code" in (ve.metadata.get("show_name") or "")
                        or "Cracking the Maturity Code" in (ve.document_name or "")
                        or "cracking the maturity code" in (ve.heading_path or "").lower()
                        or "@MaturityCode" in (ve.metadata.get("canonical_url") or "")
                    )
                ]
                # If an exact episode was requested for TNT but not found, prevent vector fallback to any episode
                if is_exact_ep_query and not ep_evidence:
                    vector_evidence = [
                        ve for ve in vector_evidence
                        if ve.metadata.get("content_kind") != "podcast_episode"
                        and ve.metadata.get("episode_number") is None
                    ]
        elif is_webinar_specific:
            # Filter out podcast content so the podcast channel is not confused with the webinar channel
            vector_evidence = [
                ve for ve in vector_evidence
                if not (
                    ve.metadata.get("content_kind") == "podcast_episode"
                    or "The Nav Thethi Show" in (ve.document_name or "")
                    or "Podcasts" in (ve.document_name or "")
                    or "The Nav Thethi Show" in (ve.section or "")
                    or "@thenavthethishow" in (ve.content or "").lower()
                )
            ]

        # Entity-based conflict filtering and fair attribution for vector evidence
        target_entities = detect_query_entities(query.query_text, KNOWN_GUESTS, GUEST_ALIASES)
        if target_entities:
            filtered_vector = []
            for ve in vector_evidence:
                cand_guest = ve.metadata.get("guest_name")
                ve_text = f"{ve.heading_path or ''} {ve.content or ''}".lower()

                # 1. Reject if structured guest_name conflicts with any target entity
                if cand_guest:
                    is_cand_match = any(match_person_entity(t, ve_text, candidate_guest_name=cand_guest)[0] for t in target_entities)
                    if not is_cand_match and any(names_conflict(t, cand_guest) for t in target_entities):
                        continue

                # 2. Reject if candidate text specifically features a conflicting person sharing a first name
                has_conflict = False
                for t in target_entities:
                    for kg in KNOWN_GUESTS:
                        if names_conflict(t, kg):
                            kg_tokens = [tok for tok in kg.lower().split() if len(tok) >= 2]
                            if len(kg_tokens) >= 2 and all(re.search(rf'\b{re.escape(tok)}\b', ve_text) for tok in kg_tokens):
                                is_t_in_cand, _, _ = match_person_entity(t, ve_text, candidate_guest_name=cand_guest)
                                if not is_t_in_cand:
                                    has_conflict = True
                                    break
                    if has_conflict:
                        break
                if has_conflict:
                    continue

                # 3. Label matching entity if any
                for t in target_entities:
                    is_m, score, _ = match_person_entity(t, ve_text, candidate_guest_name=cand_guest)
                    if is_m:
                        ve.metadata["target_entity"] = t
                        ve.metadata["entity_score"] = score
                        break

                filtered_vector.append(ve)
            vector_evidence = filtered_vector

        # Combine authoritative records (at rank 1) with vector evidence, deduplicated by chunk_id and content
        if target_entities and len(target_entities) > 1:
            per_entity_limit = max(2, query.top_k // len(target_entities))
            combined = []
            seen_ids = set()
            seen_content = set()
            all_pool = list(authoritative) + list(vector_evidence)

            # Pass 1: Allocate up to per_entity_limit for each target entity
            for t in target_entities:
                count = 0
                for e in all_pool:
                    if e.metadata.get("target_entity") == t:
                        c_norm = " ".join(e.content.split()) if e.content else ""
                        if e.chunk_id not in seen_ids and (not c_norm or c_norm not in seen_content):
                            seen_ids.add(e.chunk_id)
                            if c_norm:
                                seen_content.add(c_norm)
                            combined.append(e)
                            count += 1
                            if count >= per_entity_limit:
                                break

            # Pass 2: Fill remaining slots from pool
            effective_limit = max(query.top_k, len(combined))
            for e in all_pool:
                if len(combined) >= effective_limit:
                    break
                c_norm = " ".join(e.content.split()) if e.content else ""
                if e.chunk_id not in seen_ids and (not c_norm or c_norm not in seen_content):
                    seen_ids.add(e.chunk_id)
                    if c_norm:
                        seen_content.add(c_norm)
                    combined.append(e)

            return combined[:effective_limit]

        else:
            combined = list(authoritative)
            seen_ids = {e.chunk_id for e in combined}
            seen_content = {" ".join(e.content.split()) for e in combined if e.content}
            for ve in vector_evidence:
                content_norm = " ".join(ve.content.split()) if ve.content else ""
                if ve.chunk_id not in seen_ids and (not content_norm or content_norm not in seen_content):
                    seen_ids.add(ve.chunk_id)
                    if content_norm:
                        seen_content.add(content_norm)
                    combined.append(ve)

            effective_limit = max(query.top_k, len(authoritative))
            return combined[:effective_limit]

    def _chunk_matches_episode(self, chunk: DocumentChunkModel, ep_num: int) -> bool:
        """Strict verification that a candidate chunk matches the target episode number."""
        meta = chunk.chunk_metadata or {}
        # Exclude webinars from podcast episode matching
        if meta.get("content_kind") == "webinar" or meta.get("is_webinar") is True or meta.get("webinar_number") is not None:
            return False

        hp = chunk.heading_path or ""
        if re.search(r'\b(?:W\d+|Webinar\s*\d+)\b', hp, re.IGNORECASE) and not re.search(r'\b(?:E|Episode|EP)\s*[:#]?\s*\d+\b', hp, re.IGNORECASE):
            return False

        for k in ("episode_number", "episode_number_normalized"):
            val = meta.get(k)
            if val is not None:
                try:
                    if int(val) == ep_num:
                        return True
                    else:
                        return False
                except (ValueError, TypeError):
                    pass
        m_hp = re.search(r'\b(?:E|Episode|EP)\s*[:#]?\s*(\d+)\b', hp, re.IGNORECASE)
        if m_hp:
            return int(m_hp.group(1)) == ep_num
        return False

    def _extract_chunks_from_db_result(self, res: Any) -> List[DocumentChunkModel]:
        """Safely extract DocumentChunkModel list from db result supporting real SQLAlchemy results and test mocks."""
        raw_chunks = []
        if hasattr(res, "scalars"):
            try:
                ret = res.scalars()
                if hasattr(ret, "all"):
                    val = ret.all()
                    if isinstance(val, (list, tuple)):
                        raw_chunks = list(val)
            except Exception:
                pass
        if not raw_chunks and hasattr(res, "scalar_one_or_none"):
            try:
                single = res.scalar_one_or_none()
                if single is not None and (getattr(single, "id", None) is not None or getattr(single, "chunk_metadata", None) is not None or hasattr(single, "content")):
                    raw_chunks = [single]
            except Exception:
                pass
        return raw_chunks

    def _identify_chunk_show_name(self, chunk: DocumentChunkModel) -> str:
        """Determine canonical show display name for a podcast chunk."""
        meta = chunk.chunk_metadata or {}
        show = meta.get("show_name") or ""
        h_path = (chunk.heading_path or "").lower()
        c_url = (meta.get("canonical_url") or "").lower()
        if "cracking" in show.lower() or "cracking the maturity code" in h_path or "@maturitycode" in c_url:
            return "Cracking the Maturity Code"
        if "the nav thethi show" in show.lower() or "the nav thethi show" in h_path or "the-nav-thethi-show" in c_url:
            return "The Nav Thethi Show"
        return show or "The Nav Thethi Show"

    def _clean_and_populate_episode_evidence(self, ev: RetrievedEvidence, chunk: DocumentChunkModel) -> None:
        """Ensure title, show_name, guest_name, and watch_url are properly extracted and populated."""
        if not ev.metadata:
            ev.metadata = {}

        # 1. Show Name
        show_name = self._identify_chunk_show_name(chunk)
        ev.metadata["show_name"] = show_name

        # 2. Episode Title
        title = extract_clean_episode_title(ev.metadata, chunk.heading_path)
        if title:
            ev.metadata["title"] = title
            ev.metadata["episode_title"] = title

        # 3. Watch URL
        watch_url = ev.metadata.get("watch_url") or ev.metadata.get("direct_watch_url")
        if not watch_url:
            m_url = re.search(r'https://(?:www\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]+)', chunk.content or "")
            if m_url:
                watch_url = m_url.group(0)
                ev.metadata["watch_url"] = watch_url
        if watch_url and not ev.metadata.get("canonical_url"):
            ev.metadata["canonical_url"] = watch_url

    async def _lookup_exact_episode(
        self,
        query_text: str
    ) -> Union[RetrievedEvidence, List[RetrievedEvidence], None]:
        """Looks up exact podcast episode by episode number with strict show awareness and ambiguity detection."""
        m = re.search(r'\b(?:episode|ep|e|number)\s*[:#]?\s*(\d+)\b', query_text, re.IGNORECASE)
        if not m:
            m = re.search(r'^\s*E\s*(\d+)\b', query_text, re.IGNORECASE)
        if not m and re.match(r'^\s*(\d+)\.?\s*$', query_text):
            m = re.match(r'^\s*(\d+)\.?\s*$', query_text)

        if not m:
            return None

        ep_num = int(m.group(1))

        # 1. Resolve channel/show target
        target_cid = None
        channel_name = None
        is_unverified = False

        if self.youtube_service:
            target_cid, channel_name, is_unverified = self.youtube_service.resolve_channel_target(
                query_text,
                default_to_primary=False
            )
        else:
            q_low = query_text.lower()
            if re.search(r'\bctnc\b', q_low):
                is_unverified = True
                channel_name = "CTNC"
            elif re.search(r'\b(?:ctmc|cmtc|ctm|maturity\s*code|cracking\s+the\s+maturity\s+code)\b', q_low):
                target_cid = "UCAXegx7fGly_3S-urgpg3vQ"
                channel_name = "Cracking the Maturity Code (CTMC)"
            elif re.search(r'\b(?:tnt|tnts|the\s+nav\s+thethi\s+show|nav\s+thethi\s+show|nav\s+thethi\s+podcast)\b', q_low):
                target_cid = "UC096iJatjqhDG0JQrjtEK2Q"
                channel_name = "The Nav Thethi Show (TNT)"

        # 2. If the user queried an unverified channel (e.g. CTNC or unrecognized show name), return notice immediately
        if is_unverified:
            return RetrievedEvidence(
                chunk_id="unverified-channel-notice",
                document_id="unverified-channel-doc",
                document_name=f"Channel Inquiry: {channel_name or 'Unverified'}",
                content=(
                    f"I don't have verified information regarding '{channel_name or 'the requested show'}'. "
                    "Nav Thethi's official media channels are:\n"
                    "- **The Nav Thethi Show (TNT)**: Nav's official podcast featuring executive interviews and go-to-market strategy.\n"
                    "- **Cracking the Maturity Code (CTMC)**: Official YouTube channel hosting live webinars, strategic maturity audits, and C-suite panels.\n\n"
                    f"There are no verified episodes or media records for '{channel_name or 'the requested show'}'."
                ),
                similarity_score=1.0,
                token_count=60,
                source_type="canonical_media",
                scope_type="company",
                section="Official Channels",
                heading_path="Media > Official Channels",
                metadata={
                    "unverified_channel": True,
                    "channel_queried": channel_name,
                    "content_kind": "unverified_channel_notice",
                    "live_verified": False
                }
            )

        # 3. Base episode conditions
        base_conditions = [
            or_(
                DocumentChunkModel.chunk_metadata["content_kind"].astext == "podcast_episode",
                DocumentChunkModel.heading_path.ilike("%Episode%"),
                DocumentChunkModel.heading_path.ilike("%Podcasts%")
            ),
            or_(
                DocumentChunkModel.chunk_metadata["is_webinar"].astext.is_(None),
                DocumentChunkModel.chunk_metadata["is_webinar"].astext != "true"
            ),
            or_(
                DocumentChunkModel.chunk_metadata["content_kind"].astext.is_(None),
                DocumentChunkModel.chunk_metadata["content_kind"].astext != "webinar"
            ),
            or_(
                DocumentChunkModel.chunk_metadata["episode_number"].astext == str(ep_num),
                DocumentChunkModel.chunk_metadata["episode_number_normalized"].astext == str(ep_num),
                DocumentChunkModel.heading_path.ilike(f"%Episode {ep_num}:%"),
                DocumentChunkModel.heading_path.ilike(f"%Episode {ep_num} %"),
                DocumentChunkModel.heading_path.ilike(f"%| E{ep_num}"),
                DocumentChunkModel.heading_path.ilike(f"%| E{ep_num} >%"),
                DocumentChunkModel.heading_path.ilike(f"%| E{ep_num} |%"),
                DocumentChunkModel.content.ilike(f"%Episode {ep_num}:%"),
                DocumentChunkModel.content.ilike(f"%| E{ep_num}\n%")
            )
        ]

        # 4. Explicit show identification
        if target_cid is not None:
            is_ctmc_target = (
                (channel_name and "cracking" in channel_name.lower())
                or (self.youtube_service and target_cid == getattr(self.youtube_service, "secondary_channel_id", ""))
                or (target_cid == "UCAXegx7fGly_3S-urgpg3vQ")
            )
            if is_ctmc_target:
                show_condition = or_(
                    DocumentChunkModel.chunk_metadata["show_name"].astext.ilike("%cracking the maturity code%"),
                    DocumentChunkModel.heading_path.ilike("%cracking the maturity code%"),
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%@MaturityCode%"),
                    DocumentChunkModel.content.ilike("%cracking the maturity code%")
                )
            else:
                show_condition = or_(
                    DocumentChunkModel.chunk_metadata["show_name"].astext.ilike("%the nav thethi show%"),
                    DocumentChunkModel.heading_path.ilike("%the nav thethi show%"),
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%the-nav-thethi-show%"),
                    DocumentChunkModel.content.ilike("%the nav thethi show%")
                )

            stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(and_(*base_conditions, show_condition))
                .order_by(DocumentChunkModel.chunk_index.asc())
            )
            res = await self.session.execute(stmt)
            raw_chunks = self._extract_chunks_from_db_result(res)
            chunks = [c for c in raw_chunks if self._chunk_matches_episode(c, ep_num)]

            if chunks:
                best_chunk = chunks[0]
                for c in chunks:
                    if c.chunk_metadata and (c.chunk_metadata.get("guest_name") or c.chunk_metadata.get("watch_url")):
                        best_chunk = c
                        break
                ev = self._chunk_to_authoritative_evidence(best_chunk, score=1.0)
                self._clean_and_populate_episode_evidence(ev, best_chunk)
                return ev

            # Fallback to live YouTube episode lookup by episode number strictly on the requested channel
            if self.youtube_service:
                try:
                    live_ep = await self.youtube_service.get_episode_by_number(ep_num, channel_id=target_cid)
                    if live_ep:
                        return self._youtube_episode_to_evidence(live_ep)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning(f"Error looking up episode {ep_num} on YouTube: {e}")

            return None

        # 5. Unspecified show: Query across all shows and detect ambiguity
        stmt = (
            select(DocumentChunkModel)
            .options(selectinload(DocumentChunkModel.document))
            .where(and_(*base_conditions))
            .order_by(DocumentChunkModel.chunk_index.asc())
        )
        res = await self.session.execute(stmt)
        raw_chunks = self._extract_chunks_from_db_result(res)
        chunks = [c for c in raw_chunks if self._chunk_matches_episode(c, ep_num)]

        show_chunks: Dict[str, DocumentChunkModel] = {}
        for c in chunks:
            s_name = self._identify_chunk_show_name(c)
            if s_name not in show_chunks:
                show_chunks[s_name] = c
            else:
                prev = show_chunks[s_name]
                if not (prev.chunk_metadata or {}).get("guest_name") and (c.chunk_metadata or {}).get("guest_name"):
                    show_chunks[s_name] = c

        if len(show_chunks) == 0:
            # Fallback to live YouTube episode lookup by episode number on primary channel
            if self.youtube_service:
                try:
                    live_ep = await self.youtube_service.get_episode_by_number(ep_num)
                    if live_ep:
                        return self._youtube_episode_to_evidence(live_ep)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning(f"Error looking up episode {ep_num} on YouTube: {e}")
            return None

        if len(show_chunks) == 1:
            single_chunk = next(iter(show_chunks.values()))
            ev = self._chunk_to_authoritative_evidence(single_chunk, score=1.0)
            self._clean_and_populate_episode_evidence(ev, single_chunk)
            return ev

        # Multiple distinct shows have matching episodes: Preserve both records for disambiguation
        ambiguous_evidence_list: List[RetrievedEvidence] = []
        ambiguous_summary: List[Dict[str, Any]] = []

        for s_name, c in show_chunks.items():
            ev = self._chunk_to_authoritative_evidence(c, score=1.0)
            self._clean_and_populate_episode_evidence(ev, c)
            ambiguous_summary.append({
                "show_name": s_name,
                "episode_number": ep_num,
                "title": ev.metadata.get("title") or ev.metadata.get("episode_title") or f"Episode {ep_num}",
                "guest_name": ev.metadata.get("guest_name") or "",
                "watch_url": ev.metadata.get("watch_url") or ev.metadata.get("canonical_url") or ""
            })
            ambiguous_evidence_list.append(ev)

        for ev in ambiguous_evidence_list:
            ev.metadata["ambiguous_episode_referent"] = True
            ev.metadata["ambiguous_episodes"] = ambiguous_summary

        return ambiguous_evidence_list

    async def _lookup_latest_episode(self, query_text: str) -> Optional[RetrievedEvidence]:
        """Finds the authoritative latest published podcast episode using live YouTube discovery with DB fallback."""
        import re
        # Explicit webinar queries must not be handled by the episode-specific retrieval path
        if re.search(r'\b(?:webinar|webinars)\b', query_text, re.IGNORECASE) and not re.search(r'\b(?:podcast|podcasts|episode|episodes)\b', query_text, re.IGNORECASE):
            return None

        # If the query is asking about a specific verified guest or person, bypass general latest episode lookup
        # so that _lookup_guest_or_person handles retrieving that specific guest's latest episode.
        target_guests = [
            g for g in detect_query_entities(query_text, KNOWN_GUESTS, GUEST_ALIASES)
            if g in KNOWN_GUESTS or any(g == v for v in GUEST_ALIASES.values())
        ]
        if target_guests:
            return None

        is_latest_episode_query = bool(re.search(
            r'\b(?:latest|lastest|most\s+recent|newest|recent|last)\b[^\.\?\!]*\b(?:episodes?|epsidodes?|epsiodes?|episdes?|episdoes?|epiosdes?|eposodes?|eps?|podcasts?|podacsts?|shows?|interviews?|sessions?)\b|'
            r'\b(?:who\s+(?:is|was)\s+(?:the\s+)?(?:latest|lastest|last|most\s+recent|recent)\s+guest)\b|'
            r'\b(?:last\s+guest|recent\s+guest)\b|\b(?:and\s+the\s+recent\s+one\??)\b|'
            r'\b(?:give\s+me\s+the\s+(?:direct\s+)?link\s+to\s+the\s+latest\s+(?:podcasts?|podacsts?|episodes?|epsidodes?|epsiodes?|episdes?|eps?))\b|'
            r'\b(?:what\s+was\s+the\s+latest\s+(?:episodes?|epsidodes?|epsiodes?|episdes?|eps?|podcasts?)\s+about)\b|\b(?:direct\s+link\s+to\s+the\s+latest\s+(?:episodes?|epsidodes?|epsiodes?|episdes?|eps?|podcasts?))\b|'
            r'\b(?:latest|lastest|last|newest|recent)\s+(?:episodes?|epsidodes?|epsiodes?|episdes?|eps?|podcasts?)\s+(?:in|of|on)\s+(?:ctmc|cmtc|ctnc|tnt|tnts|the\s+nav\s+thethi\s+show|cracking\s+the\s+maturity\s+code)\b|'
            r'\b(?:latest|lastest|last|newest|recent)\s+(?:ctmc|cmtc|tnt|tnts)\s+(?:episodes?|epsidodes?|epsiodes?|episdes?|eps?|podcasts?)?\b|'
            r'\b(?:what\s+is\s+the\s+latest\s+(?:in|of|on)\s+(?:ctmc|cmtc|tnt|tnts))\b',
            query_text,
            re.IGNORECASE
        ))
        if not is_latest_episode_query:
            return None

        # 1. Attempt live resolution from YouTube with channel target resolution
        live_ep: Optional[YouTubeEpisode] = None
        target_cid = None
        channel_name = "The Nav Thethi Show (TNT)"
        is_unverified = False

        if self.youtube_service:
            target_cid, channel_name, is_unverified = self.youtube_service.resolve_channel_target(query_text)
            if is_unverified:
                return RetrievedEvidence(
                    chunk_id="unverified-channel-notice",
                    document_id="unverified-channel-doc",
                    document_name=f"Channel Inquiry: {channel_name}",
                    content=(
                        f"I don't have verified information regarding '{channel_name}'. "
                        "Nav Thethi's official media channels are:\n"
                        "- **The Nav Thethi Show (TNT)**: Nav's official podcast featuring executive interviews and go-to-market strategy.\n"
                        "- **Cracking the Maturity Code (CTMC)**: Official YouTube channel hosting live webinars, strategic maturity audits, and C-suite panels.\n\n"
                        f"There are no verified episodes or media records for '{channel_name}'."
                    ),
                    similarity_score=1.0,
                    token_count=60,
                    source_type="canonical_media",
                    scope_type="company",
                    section="Official Channels",
                    heading_path="Media > Official Channels",
                    metadata={
                        "unverified_channel": True,
                        "channel_queried": channel_name,
                        "content_kind": "unverified_channel_notice",
                        "live_verified": False
                    }
                )
            try:
                live_ep = await self.youtube_service.get_latest_podcast_episode(channel_id=target_cid)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"Live YouTube podcast resolution failed: {e}")

        if live_ep:
            # If target channel is CTMC, return verified live YouTube evidence directly (avoids stale historical DB chunks)
            if self.youtube_service and (
                target_cid == self.youtube_service.secondary_channel_id
                or "Cracking the Maturity Code" in channel_name
                or "CTMC" in channel_name
            ):
                return self._youtube_episode_to_evidence(
                    live_ep,
                    channel_display_name=channel_name
                )

            # Check if this live episode is already indexed in PostgreSQL
            conditions = []
            if live_ep.video_id:
                conditions.append(DocumentChunkModel.chunk_metadata["watch_url"].astext.ilike(f"%{live_ep.video_id}%"))
                conditions.append(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike(f"%{live_ep.video_id}%"))
            if live_ep.episode_number:
                conditions.append(DocumentChunkModel.chunk_metadata["episode_number"].astext == str(live_ep.episode_number))
                conditions.append(DocumentChunkModel.chunk_metadata["episode_number_normalized"].astext == str(live_ep.episode_number))

            if conditions:
                stmt = (
                    select(DocumentChunkModel)
                    .options(selectinload(DocumentChunkModel.document))
                    .where(
                        DocumentChunkModel.chunk_metadata["content_kind"].astext == "podcast_episode",
                        or_(*conditions)
                    )
                    .order_by(DocumentChunkModel.chunk_index.asc())
                    .limit(1)
                )
                res = await self.session.execute(stmt)
                chunk = res.scalar_one_or_none()
                if chunk:
                    evidence = self._chunk_to_authoritative_evidence(chunk, score=1.0)
                    evidence.metadata["live_verified"] = True
                    evidence.metadata["live_source"] = live_ep.live_source
                    if live_ep.video_id:
                        evidence.metadata["video_id"] = live_ep.video_id
                    if live_ep.title:
                        evidence.metadata["title"] = live_ep.title
                    if live_ep.canonical_url:
                        evidence.metadata["canonical_url"] = live_ep.canonical_url
                        evidence.metadata["watch_url"] = live_ep.canonical_url
                    if live_ep.published_date:
                        evidence.metadata["publication_date"] = live_ep.published_date
                    if live_ep.description and len(live_ep.description) > len(evidence.content):
                        clean_ep_title = self._clean_youtube_title(live_ep.title)
                        link_title = (clean_ep_title or evidence.metadata.get("title") or "Watch Episode").strip()
                        evidence.content = (
                            f"#### Episode {live_ep.episode_number or evidence.metadata.get('episode_number')}: {clean_ep_title or live_ep.title}\n\n"
                            f"- **Show:** The Nav Thethi Show\n"
                            f"- **Episode Number:** {live_ep.episode_number or evidence.metadata.get('episode_number')}\n"
                            f"- **Publication Date:** {live_ep.published_date}\n"
                            f"- **Guest:** {live_ep.guest_name or evidence.metadata.get('guest_name')}"
                            + (f", {live_ep.guest_role}" if live_ep.guest_role else "") + "\n"
                            f"- **Direct Watch URL:** [{link_title}]({live_ep.canonical_url})\n\n"
                            f"{live_ep.description}"
                        )
                    return evidence

            # Brand new episode on YouTube not yet indexed in database
            return self._youtube_episode_to_evidence(
                live_ep,
                channel_display_name=channel_name
            )

        # 2. Fallback to existing verified podcast archive in PostgreSQL
        return await self._lookup_latest_episode_from_db(channel_id=target_cid, channel_name=channel_name)

    @staticmethod
    def _clean_youtube_title(title: Optional[str]) -> str:
        """
        Extract ONLY the core episode/video title, stripping out guest names,
        guest roles, series names, and episode numbers (e.g. '| Zack Hamilton | E31').
        """
        if not title:
            return ""
        import re
        t = title.strip()
        if "|" in t:
            parts = [p.strip() for p in t.split("|") if p.strip()]
            if parts:
                t = parts[0]
        t = re.sub(r'\s*[-–—]\s*(?:E|Ep\.?|Episode|W|Webinar|Session)\s*\d+\b.*$', '', t, flags=re.IGNORECASE)
        t = re.sub(r'\s*[\(\[](?:E|Ep\.?|Episode|W|Webinar|Session)\s*\d+[\)\]]$', '', t, flags=re.IGNORECASE)
        return t.strip()

    def _youtube_episode_to_evidence(
        self,
        live_ep: YouTubeEpisode,
        channel_display_name: Optional[str] = None
    ) -> RetrievedEvidence:
        """Convert a live YouTube episode into a RetrievedEvidence object."""
        guest_display = live_ep.guest_name or "Special Guest"
        if live_ep.guest_role:
            guest_display += f", {live_ep.guest_role}"

        ep_num_str = str(live_ep.episode_number) if live_ep.episode_number is not None else "Latest"

        channel_title = channel_display_name or live_ep.channel_title
        if not channel_title:
            if self.youtube_service and live_ep.channel_id == getattr(self.youtube_service, "secondary_channel_id", ""):
                channel_title = "Cracking the Maturity Code (CTMC)"
            else:
                channel_title = "The Nav Thethi Show (TNT)"

        is_webinar = bool(live_ep.is_webinar)
        content_kind = "webinar" if is_webinar else "podcast_episode"
        clean_ep_title = self._clean_youtube_title(live_ep.title)

        if is_webinar:
            header_line = f"#### Webinar / Live Session: {clean_ep_title or live_ep.title}"
            num_line = f"- **Webinar / Session Number:** {ep_num_str}\n"
            link_title = (clean_ep_title or f"Webinar {ep_num_str} Recording").strip()
            url_line = f"- **Direct Watch URL / Webinar Recording:** [{link_title}]({live_ep.canonical_url})\n\n"
        else:
            header_line = f"#### Episode {ep_num_str}: {clean_ep_title or live_ep.title}"
            num_line = f"- **Episode Number:** {ep_num_str}\n"
            link_title = (clean_ep_title or f"Episode {ep_num_str}").strip()
            url_line = f"- **Direct Watch URL:** [{link_title}]({live_ep.canonical_url})\n\n"

        content_str = (
            f"{header_line}\n\n"
            f"- **Show / Channel:** {channel_title}\n"
            f"{num_line}"
            f"- **Publication Date:** {live_ep.published_date}\n"
            f"- **Event Status:** Past / Broadcasted (Recorded)\n"
            + (f"- **Guest:** {guest_display}\n" if live_ep.guest_name else "") +
            f"{url_line}"
            f"{live_ep.description}"
        )

        return RetrievedEvidence(
            chunk_id=f"youtube-live-{live_ep.video_id}",
            document_id=f"youtube-doc-{live_ep.video_id}",
            document_name=f"{channel_title} {'Webinar' if is_webinar else 'Episode'} {ep_num_str}",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section=channel_title,
            heading_path=f"{channel_title} > Episode {ep_num_str}",
            metadata={
                "content_kind": content_kind,
                "is_webinar": is_webinar,
                "title": live_ep.title,
                "episode_number": live_ep.episode_number,
                "guest_name": live_ep.guest_name,
                "guest_role": live_ep.guest_role,
                "publication_date": live_ep.published_date,
                "event_date": live_ep.published_date,
                "event_status": "past",
                "canonical_url": live_ep.canonical_url,
                "watch_url": live_ep.canonical_url,
                "recording_url": live_ep.canonical_url,
                "live_verified": True,
                "recording_verified": True,
                "live_source": live_ep.live_source,
                "video_id": live_ep.video_id,
                "channel_id": live_ep.channel_id,
                "channel_title": channel_title
            }
        )

    def _youtube_video_to_evidence(self, video: YouTubeVideoMetadata) -> RetrievedEvidence:
        """Convert a YouTube video metadata object into a RetrievedEvidence object."""
        stats_line = ""
        if video.view_count is not None:
            stats_line += f"- **Views:** {video.view_count:,}\n"
        if video.like_count is not None:
            stats_line += f"- **Likes:** {video.like_count:,}\n"

        if video.is_short or (0 < video.duration_seconds <= 180):
            format_line = f"- **Format:** YouTube Short / Clip (Duration: {video.duration_seconds}s)\n"
        elif video.is_episode:
            format_line = f"- **Format:** Full Podcast Episode (Duration: {video.duration_seconds // 60}m {video.duration_seconds % 60}s)\n"
        elif video.is_webinar:
            format_line = f"- **Format:** Full Webinar / Executive Audit\n"
        else:
            format_line = f"- **Format:** Full Video\n"

        stale_note = f"- **Note:** Information retrieved from cache (as of {video.published_date})\n" if video.is_stale else ""
        vid_title = (self._clean_youtube_title(video.title) or "YouTube Video").strip()
        content_str = (
            f"#### YouTube Video: {vid_title}\n\n"
            f"- **Channel:** {video.channel_title}\n"
            f"- **Publication Date:** {video.published_date}\n"
            f"- **Direct Watch URL:** [{vid_title}]({video.canonical_url})\n"
            + format_line
            + stats_line +
            (f"- **Episode Number:** {video.episode_number}\n" if video.episode_number else "") +
            (f"- **Guest:** {video.guest_name}\n" if video.guest_name else "") +
            stale_note +
            f"\n{video.description}"
        )

        return RetrievedEvidence(
            chunk_id=f"youtube-video-{video.video_id}",
            document_id=f"youtube-doc-{video.video_id}",
            document_name=f"{video.channel_title} (YouTube Video)",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="YouTube Media",
            heading_path=f"YouTube > {video.channel_title} > {video.title}",
            metadata={
                "content_kind": "youtube_video",
                "title": video.title,
                "video_id": video.video_id,
                "channel_id": video.channel_id,
                "channel_title": video.channel_title,
                "publication_date": video.published_date,
                "canonical_url": video.canonical_url,
                "watch_url": video.canonical_url,
                "view_count": video.view_count,
                "like_count": video.like_count,
                "is_episode": video.is_episode,
                "is_short": video.is_short,
                "duration_seconds": video.duration_seconds,
                "episode_number": video.episode_number,
                "guest_name": video.guest_name,
                "is_stale": video.is_stale,
                "live_verified": True,
                "live_source": video.live_source
            }
        )

    async def _lookup_latest_uploads(self, query_text: str) -> List[RetrievedEvidence]:
        """Looks up the most recent video uploads from the channel using live YouTube discovery."""
        import re
        is_uploads_query = bool(re.search(
            r'\b(?:latest|newest|recent|most\s+recent)\s+(?:videos?|uploads?|clips?)\b|\b(?:videos?\s+uploaded\s+to\s+(?:our|the)\s+channel)\b|\b(?:latest\s+channel\s+uploads?)\b|\b(?:what\s+are\s+the\s+latest\s+videos)\b',
            query_text,
            re.IGNORECASE
        )) and not bool(re.search(r'\b(?:latest\s+episode|latest\s+podcast)\b', query_text, re.IGNORECASE))
        if not is_uploads_query or not self.youtube_service:
            return []

        try:
            uploads = await self.youtube_service.get_latest_uploads(limit=3)
            return [self._youtube_video_to_evidence(v) for v in uploads]
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Error fetching latest uploads from YouTube: {e}")
            return []

    async def _lookup_latest_appearance(
        self,
        query_text: str,
        intent_flagged: bool = False,
    ) -> Optional[RetrievedEvidence]:
        """Answers "latest appearance" questions with the newest video across both official YouTube channels.

        ``intent_flagged`` is the intent analyzer's decision (metadata.asks_latest_media), which understands any
        wording. The word check is only a backup for when that flag is missing.
        """
        service = self.youtube_service
        if not service or not (intent_flagged or is_latest_appearance_query(query_text)):
            return None

        # A question about a specific known guest is handled by the guest lookup.
        target_guests = [
            g for g in detect_query_entities(query_text, KNOWN_GUESTS, GUEST_ALIASES)
            if g in KNOWN_GUESTS or any(g == v for v in GUEST_ALIASES.values())
        ]
        if target_guests:
            return None

        try:
            named_channel_id, _channel_name, is_unverified = service.resolve_channel_target(
                query_text, default_to_primary=False
            )
            if is_unverified:
                return None  # unverified channel names follow the unverified-channel path
            if named_channel_id:
                channel_ids = [named_channel_id]
            else:
                secondary_id = service.secondary_channel_id or await service.resolve_channel_id(
                    service.secondary_channel_handle
                )
                channel_ids = [service.primary_channel_id, secondary_id]

            newest = await newest_videos_across_channels(service, channel_ids, limit=1)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Error resolving latest appearance: {e}")
            return None

        if not newest.videos:
            return None

        evidence = self._youtube_video_to_evidence(newest.videos[0])
        scope_note = (
            "the newest video on the requested channel"
            if len(newest.channels_checked) + len(newest.channels_failed) == 1
            else "the newest video across both official YouTube channels (The Nav Thethi Show and Maturity Code)"
        )
        header = f"**Latest appearance:** this is {scope_note}, checked live.\n\n"
        if newest.channels_failed:
            header += "**Note:** one channel could not be checked live, so a newer video there may be missing.\n\n"
        evidence.content = header + evidence.content
        evidence.token_count = len(evidence.content.split())
        evidence.metadata["latest_across_channels"] = True
        evidence.metadata["channels_checked"] = list(newest.channels_checked)
        evidence.metadata["channels_failed"] = list(newest.channels_failed)
        return evidence

    async def _lookup_video_stats(self, query_text: str) -> Optional[RetrievedEvidence]:
        """Looks up view count and statistics for a specific video."""
        import re
        is_stats_query = bool(re.search(
            r'\b(?:how\s+many\s+views|view\s+count|number\s+of\s+views|views\s+does\s+.*have|video\s+stats|statistics\s+for)\b',
            query_text,
            re.IGNORECASE
        ))
        if not is_stats_query or not self.youtube_service:
            return None

        try:
            stats = await self.youtube_service.get_video_statistics(query_text)
            if not stats:
                return None
            views_str = f"{stats['view_count']:,}" if stats.get('view_count') is not None else "unavailable"
            stat_title = (self._clean_youtube_title(stats.get("title")) or "YouTube Video").strip()
            content_str = (
                f"#### YouTube Video Statistics: {stat_title}\n\n"
                f"- **Video Title:** {stats['title']}\n"
                f"- **Direct Watch URL:** [{stat_title}]({stats['canonical_url']})\n"
                f"- **View Count:** {views_str} views\n"
                f"- **Publication Date:** {stats.get('published_date', 'Unknown')}\n"
            )
            return RetrievedEvidence(
                chunk_id=f"youtube-stats-{stats['video_id']}",
                document_id=f"youtube-stats-doc-{stats['video_id']}",
                document_name="YouTube Video Statistics",
                content=content_str,
                similarity_score=1.0,
                token_count=len(content_str.split()),
                source_type="PUBLISHED_CONTENT",
                scope_type="shared",
                section="YouTube Media",
                heading_path=f"YouTube > Statistics > {stats['title']}",
                metadata=stats
            )
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Error looking up video statistics: {e}")
            return None

    async def _lookup_topic_videos(self, query_text: str) -> List[RetrievedEvidence]:
        """Looks up videos on a specific topic or theme from YouTube channels."""
        import re
        m = re.search(
            r'\b(?:show\s+me\s+(?:the\s+)?videos?\s+about|find\s+videos?\s+about|videos?\s+about|videos?\s+on\s+|newest\s+video\s+about|latest\s+video\s+about)\s+([^\.\?\!]+)',
            query_text,
            re.IGNORECASE
        )
        if not m or not self.youtube_service:
            return []

        topic = m.group(1).strip()
        try:
            matches = await self.youtube_service.search_videos(topic, limit=3)
            return [self._youtube_video_to_evidence(v) for v in matches]
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Error searching videos by topic: {e}")
            return []

    async def _lookup_channels_overview(self, query_text: str) -> Optional[RetrievedEvidence]:
        """Provides an authoritative breakdown of both official YouTube channels."""
        import re
        is_channels_query = (bool(re.search(
            r'\b(?:(?:two|both|all)\s+)?(?:youtube\s+channels?|channels?\s+on\s+youtube)\b|'
            r'\b(?:what\s+are\s+(?:our|the|nav(?:s|\'s)?)\s+youtube\s+channels?)\b|'
            r'\b(?:do\s+we\s+have\s+(?:two|2)\s+youtube\s+channels?)\b|'
            r'\b(?:official\s+youtube\s+channels?)\b|'
            r'\b(?:(?:does|is)\s+nav\s+(?:also\s+)?(?:have|host|do|run)\s+(?:a\s+)?(?:podcast|podcasts|show|shows|youtube))\b|'
            r'\b(?:what\s+(?:podcast|podcasts|show|shows)\s+(?:does|is|are)?\s*nav)\b|'
            r'\b(?:nav(?:s|\'s)?\s+(?:podcasts?|shows?|youtube\s+channels?))\b|'
            r'\b(?:what\s+(?:is|are)\s+nav(?:s|\'s)?\s+(?:podcasts?|shows?))\b|'
            r'\b(?:tell\s+me\s+about\s+(?:nav(?:s|\'s)?\s+)?(?:podcasts?|shows?|youtube\s+channels?))\b',
            query_text,
            re.IGNORECASE
        )) and not bool(re.search(r'\b(?:latest|recent|newest|last|most\s+recent|episode\s+\d+|e\d+)\b', query_text, re.IGNORECASE)))
        if not is_channels_query:
            return None

        content_str = (
            "#### Official YouTube Channels\n\n"
            "Nav operates **two official YouTube channels**:\n\n"
            "1. **[The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow)** (@TheNavThethiShow):\n"
            "   - Dedicated to full podcast episodes, executive interviews, and guest discussions exploring C-suite realities and AI transformation.\n\n"
            "2. **[Maturity Code](https://www.youtube.com/@MaturityCode/)** (@MaturityCode):\n"
            "   - Corporate media property of TNT4 dedicated to executive webinars, webinar sessions (*The State of Strategic Maturity*), and the *Cracking the Maturity Code* (CTMC) series.\n"
        )

        return RetrievedEvidence(
            chunk_id="youtube-channels-overview",
            document_id="youtube-channels-overview-doc",
            document_name="Official YouTube Channels",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="YouTube Media",
            heading_path="YouTube > Channels Overview",
            metadata={
                "content_kind": "youtube_channels_overview",
                "the_nav_thethi_show": "https://www.youtube.com/@TheNavThethiShow",
                "maturity_code": "https://www.youtube.com/@MaturityCode/",
                "canonical_url": "https://www.youtube.com/@TheNavThethiShow",
                "watch_url": "https://www.youtube.com/@TheNavThethiShow"
            }
        )

    async def _lookup_guest_or_person(self, query_text: str) -> List[RetrievedEvidence]:
        """Looks up guests or featured executives mentioned in podcasts, webinars, or media."""
        import re
        q_lower = query_text.lower()

        # Multi-entity detection: extracts all distinct entities in query_text
        target_names = detect_query_entities(query_text, KNOWN_GUESTS, GUEST_ALIASES)
        if not target_names:
            return []

        # Determine evidence budget per entity
        num_entities = len(target_names)
        if num_entities == 1:
            per_entity_limit = 4
        elif num_entities == 2:
            per_entity_limit = 2
        else:
            per_entity_limit = 2

        evidence_by_entity: Dict[str, List[RetrievedEvidence]] = {}

        for target_name in target_names:
            entity_list: List[RetrievedEvidence] = []
            # 1. Search PostgreSQL for matching guest name in chunk metadata or episode/webinar content
            try:
                search_terms = {target_name}
                for k, v in GUEST_ALIASES.items():
                    if v.lower() == target_name.lower():
                        search_terms.add(k)
                        search_terms.add(v)

                db_conditions = []
                for term in search_terms:
                    db_conditions.append(DocumentChunkModel.chunk_metadata["guest_name"].astext.ilike(f"%{term}%"))
                    db_conditions.append(
                        and_(
                            DocumentChunkModel.chunk_metadata["content_kind"].astext.in_(["podcast_episode", "webinar"]),
                            DocumentChunkModel.content.ilike(f"%{term}%")
                        )
                    )
                    db_conditions.append(DocumentChunkModel.heading_path.ilike(f"%{term}%"))
                    if len(term.split()) >= 2:
                        db_conditions.append(DocumentChunkModel.content.ilike(f"%{term}%"))

                stmt = (
                    select(DocumentChunkModel)
                    .options(selectinload(DocumentChunkModel.document))
                    .where(or_(*db_conditions))
                    .order_by(DocumentChunkModel.chunk_index.asc())
                    .limit(20)
                )
                res = await self.session.execute(stmt)
                chunks = res.scalars().all()
                for c in chunks:
                    c_guest = (c.chunk_metadata or {}).get("guest_name")
                    # Reject if explicit person conflict
                    if c_guest and names_conflict(target_name, c_guest):
                        continue

                    # Verify entity match
                    c_text = f"{c.heading_path or ''} {c.content or ''}"
                    is_match, score, _ = match_person_entity(target_name, c_text, candidate_guest_name=c_guest)
                    if not is_match:
                        continue

                    ev = self._chunk_to_authoritative_evidence(c, score=1.0)
                    ev.metadata["target_entity"] = target_name
                    ev.metadata["entity_score"] = score
                    if c.chunk_metadata and c.chunk_metadata.get("direct_watch_url"):
                        dw_url = c.chunk_metadata["direct_watch_url"]
                        if "youtube.com" in dw_url or "youtu.be" in dw_url:
                            ev.metadata["canonical_url"] = dw_url
                            ev.metadata["watch_url"] = dw_url
                            ev.metadata["live_verified"] = True
                    entity_list.append(ev)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"Error querying guest from DB: {e}")

            # 2. Search YouTube if live YouTube service is available
            if self.youtube_service:
                try:
                    yt_matches = await self.youtube_service.search_videos(target_name, limit=3, prefer_full_episodes=True)
                    for v in yt_matches:
                        if v.guest_name and names_conflict(target_name, v.guest_name):
                            continue

                        v_haystack = f"{v.title} {v.description} {v.guest_name or ''}".lower()
                        is_match, score, _ = match_person_entity(target_name, v_haystack, candidate_guest_name=v.guest_name)
                        if not is_match:
                            continue

                        # Enrich direct watch URL if DB chunk matches this specific episode
                        if v.canonical_url:
                            for ev in entity_list:
                                ev_ep = ev.metadata.get("episode_number")
                                v_ep = v.episode_number
                                ep_match = False
                                if ev_ep is not None and v_ep is not None:
                                    try:
                                        ep_match = int(ev_ep) == int(v_ep)
                                    except Exception:
                                        ep_match = str(ev_ep) == str(v_ep)
                                title_match = bool(v.title and ev.metadata.get("title") and v.title.lower() == ev.metadata.get("title", "").lower())
                                # Only match on guest name if both the chunk and video lack episode numbers
                                guest_match = False
                                if ev_ep is None and v_ep is None:
                                    ev_guest = (ev.metadata.get("guest_name") or "").lower()
                                    v_guest = (v.guest_name or "").lower()
                                    guest_match = bool(v_guest and (v_guest in ev.content.lower() or v_guest in ev_guest))
                                if ep_match or title_match or guest_match:
                                    ev.metadata["canonical_url"] = v.canonical_url
                                    ev.metadata["watch_url"] = v.canonical_url
                                    ev.metadata["live_verified"] = True

                        if not any(e.metadata.get("video_id") == v.video_id for e in entity_list):
                            ev = self._youtube_video_to_evidence(v)
                            ev.metadata["target_entity"] = target_name
                            ev.metadata["entity_score"] = score
                            entity_list.append(ev)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning(f"Error searching guest on YouTube: {e}")

            # Prioritize exact entity matches, full podcast episodes, direct URLs, higher episode numbers, and publication dates
            def _ev_priority(ev: RetrievedEvidence):
                e_score = ev.metadata.get("entity_score", 0.0)
                is_full_ep = 1 if (ev.metadata.get("is_episode") and not ev.metadata.get("is_short")) or ev.metadata.get("content_kind") in ("podcast_episode", "webinar") else 0
                has_url = 1 if ev.metadata.get("canonical_url") or ev.metadata.get("watch_url") else 0
                has_ep_num = 1 if ev.metadata.get("episode_number") else 0
                ep_val = 0
                try:
                    if ev.metadata.get("episode_number"):
                        ep_val = int(ev.metadata.get("episode_number"))
                except Exception:
                    ep_val = 0
                pub_val = ev.metadata.get("publication_date") or ""
                return (e_score, is_full_ep, has_url, has_ep_num, ep_val, pub_val)

            entity_list.sort(key=_ev_priority, reverse=True)
            evidence_by_entity[target_name] = entity_list

        # Combine results across entities fairly and deduplicate
        combined_evidence: List[RetrievedEvidence] = []
        seen_ids = set()

        # First pass: Allocate up to per_entity_limit for each entity
        for target_name in target_names:
            items = evidence_by_entity.get(target_name, [])
            count = 0
            # If guest appeared in multiple distinct episodes, include top chunk of each distinct episode first
            distinct_episodes = []
            seen_ep_numbers = set()
            for ev in items:
                ep_num = ev.metadata.get("episode_number")
                if ep_num and ep_num not in seen_ep_numbers:
                    seen_ep_numbers.add(ep_num)
                    distinct_episodes.append(ev)

            for ev in distinct_episodes:
                if ev.chunk_id not in seen_ids:
                    seen_ids.add(ev.chunk_id)
                    combined_evidence.append(ev)
                    count += 1
                    if count >= per_entity_limit:
                        break

            if count < per_entity_limit:
                for ev in items:
                    if ev.chunk_id not in seen_ids:
                        seen_ids.add(ev.chunk_id)
                        combined_evidence.append(ev)
                        count += 1
                        if count >= per_entity_limit:
                            break

        # Second pass: If budget remains and single entity query, backfill up to 4
        if num_entities == 1 and len(combined_evidence) < 4:
            items = evidence_by_entity.get(target_names[0], [])
            for ev in items:
                if ev.chunk_id not in seen_ids:
                    seen_ids.add(ev.chunk_id)
                    combined_evidence.append(ev)
                    if len(combined_evidence) >= 4:
                        break

        return combined_evidence

    # ---------------------------------------------------------------------
    # Consolidated Guest Roster Discovery (structured metadata lookup)
    # ---------------------------------------------------------------------

    GUEST_ROSTER_QUERY_PATTERN = re.compile(
        # Imperative asks, e.g. "provide me a list of guests", "list all podcast guests"
        r"\b(?:list|lists|listing|give|provide|share|show|tell|name|names|find|get|see|know)\b"
        r"[^?!\n]{0,40}\b(?:me\s+)?(?:a\s+|the\s+|all\s+|every\s+|complete\s+|full\s+)?"
        r"(?:podcasts?\s+|shows?\s+|episodes?\s+|channels?\s+|interviews?\s+)?guests?\b"
        # Roster/list phrasings, e.g. "guest list", "podcast guest roster"
        r"|\bguests?\s+(?:list|roster|lineup)\b"
        r"|\b(?:podcast|show|episode|channel)s?\s+(?:guest\s+)?roster\b"
        # "all/every/complete/full guests"
        r"|\b(?:all|every|complete|full|entire)\s+(?:the\s+)?(?:podcasts?\s+|shows?\s+|episodes?\s+)?guests?\b"
        # "Who has Nav interviewed / featured / hosted ...?"
        r"|\bwho\s+(?:has|have|had|did|does|do)\s+(?:nav(?:\s+thethi)?\s+|he\s+)"
        r"?(?:interviewed|featured|hosted|welcomed|spoken\s+(?:with|to)|spoke\s+(?:with|to)|talked\s+(?:with|to))\b"
        # "Who ... appeared / was a guest / been interviewed ... (on the podcast/show)?"
        r"|\bwho\s+(?:has|have|had|was|were|are|is|did|does)[^?!\n]{0,80}"
        r"\b(?:appeared|been\s+a\s+guest|been\s+(?:on|in|featured)|featured|interviewed)\b"
        r"[^?!\n]{0,80}\b(?:podcasts?|shows?|episodes?|channels?|interviews?|tnts?|ctmc|cmtc|maturity\s*code)\b"
        # "guests who appeared / featured ... on the podcast"
        r"|\bguests?\b[^?!\n]{0,80}\b(?:appear(?:ed|s)?|been\s+(?:on|in|featured)|featured|interviewed)\b"
        r"[^?!\n]{0,80}\b(?:podcasts?|shows?|episodes?|channels?|interviews?|tnts?|ctmc|cmtc|maturity\s*code)\b"
        # "how many guests ... on the show/podcast?"
        r"|\bhow\s+many\s+(?:guests?|interviewees?|panelists?|people)\b[^?!\n]{0,50}"
        r"\b(?:podcasts?|shows?|episodes?|channels?|interviews?)\b"
        # "who's been on the podcast?"
        r"|\bwho(?:'s|’s)\s+(?:been\s+)?(?:on|in|featured\s+(?:on)?)\s+(?:the\s+)?"
        r"(?:podcasts?|shows?|channel|channels|tnts?|ctmc|cmtc)\b"
        # "who are/were the guests (on ...)?"
        r"|\bwho\s+(?:are|were)\s+(?:the\s+|nav(?:'s|’s)?\s+(?:thethi(?:'s|’s)?\s+)?)?guests?\b"
    )

    @classmethod
    def _is_guest_roster_query(cls, query_text: str) -> bool:
        """Detect consolidated guest-discovery intents (list all guests, who has Nav interviewed, etc.)."""
        if not query_text or not query_text.strip():
            return False
        q_lower = query_text.lower()

        # Recency asks ("who was the latest guest") belong to the latest-episode lookup
        if re.search(r"\b(?:latest|lastest|most\s+recent|newest|last|recent|current)\b[^?!\n]{0,30}\bguest", q_lower):
            return False

        # Unverified channel inquiries must follow the unverified-channel path
        if re.search(r"\bctnc\b", q_lower):
            return False

        # Webinar-only asks are not podcast guest rosters
        if re.search(r"\bwebinars?\b", q_lower) and not re.search(r"\bpodcasts?\b", q_lower):
            return False

        # Specific episode asks belong to the exact-episode lookup
        if re.search(r"\b(?:episode|ep)\s*[:#]?\s*\d+\b", q_lower) or re.match(r"^\s*e\s*\d+\b", q_lower):
            return False

        return bool(cls.GUEST_ROSTER_QUERY_PATTERN.search(q_lower))

    @staticmethod
    def _canonical_guest_key(name: str) -> str:
        """Canonicalize a guest display name for duplicate-proof roster grouping."""
        n = (name or "").strip().lower()
        if not n:
            return ""
        n = re.sub(r"\b(?:dr\.?|mr\.?|ms\.?|mrs\.?|prof\.?)\b", " ", n)
        n = re.sub(r"\([^)]*\)", " ", n)  # e.g. "Thomas (Tom) Fox"
        n = re.sub(r"[^a-z0-9\- ]+", " ", n)
        n = re.sub(r"\s+", " ", n).strip()
        if not n:
            return ""
        return GUEST_ALIASES.get(n) or n

    # Placeholder titles produced by low-quality YouTube-derived chunks. They carry no
    # episode identity and, when attributed to several guests at once, must not be shown.
    GENERIC_EPISODE_EXACT = {
        "podcast episode",
        "podcast",
        "episode",
        "full episode",
        "new episode",
        "video",
        "youtube video",
        "youtube",
    }
    GENERIC_EPISODE_LABEL_RE = re.compile(r"^(?:episode|ep|e)[:#\s]*\d+$", re.IGNORECASE)
    # Series/trailer names parsed as "guests" from YouTube-derived metadata.
    NON_PERSON_GUEST_LABEL_RE = re.compile(
        r"\b(?:series|playlist|trailer|compilation|highlight|highlights|webinar|season|channel)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _normalize_episode_number(value: Any) -> Optional[int]:
        """Parse a plausible podcast episode number; rejects years/ids like '2026'."""
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, int):
            n = value
        else:
            s = str(value).strip()
            m = re.search(r"\d+", s) if not s.isdigit() else None
            if not s.isdigit() and not m:
                return None
            n = int(m.group(0) if m else s)
        return n if 1 <= n <= 999 else None

    @classmethod
    def _is_generic_episode_title(cls, title: str) -> bool:
        """True for titles that carry no episode identity ('Podcast Episode', 'Episode 3')."""
        t = re.sub(r"\s+", " ", (title or "").strip().strip('"').strip("“”").strip())
        if not t:
            return True
        return t.lower() in cls.GENERIC_EPISODE_EXACT or bool(cls.GENERIC_EPISODE_LABEL_RE.match(t))

    @classmethod
    def _is_non_person_guest_label(cls, name: str) -> bool:
        """True when the parsed 'guest' is a label (a series/trailer name), not a person."""
        return bool(cls.NON_PERSON_GUEST_LABEL_RE.search((name or "").strip()))

    @staticmethod
    def _clean_roster_role(role: str) -> str:
        """Drop non-roles ('Not explicitly stated in the transcript…') and cap run-on values."""
        r = re.sub(r"\s+", " ", (role or "").strip())
        if not r or re.search(r"\bnot\s+(?:explicit(?:ly)?|named|stated|specified)\b", r, re.IGNORECASE):
            return ""
        if len(r) > 120:
            r = r[:117].rsplit(" ", 1)[0].rstrip(",;") + "…"
        return r

    @staticmethod
    def _roster_video_id(url: str) -> str:
        m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_\-]{6,})", url or "")
        return m.group(1) if m else ""

    @classmethod
    def _fix_inverted_guest_fields(cls, guest_name: str, guest_role: str) -> Tuple[str, str]:
        """
        Some indexed/live titles store 'Role (Guest)': guest_name ends up holding the role
        and guest_role holds the actual person. Swap when the stored role itself resolves to
        a verified guest name while the stored name does not (e.g. guest_name='Celebrity CMO',
        guest_role='Jeffrey Hayzlett').
        """
        gn, gr = (guest_name or "").strip(), (guest_role or "").strip()
        if gn and gr:
            gr_known = cls._canonical_guest_key(gr) in GUEST_ALIASES.values()
            gn_known = cls._canonical_guest_key(gn) in GUEST_ALIASES.values()
            if gr_known and not gn_known:
                return gr, gn
        return gn, gr

    @staticmethod
    def _roster_episode_identity(ep_number: Optional[int], watch_url: str = "", title: str = "") -> str:
        """Canonical identity for a roster episode record (dedupes chunk/live variants)."""
        if ep_number is not None:
            return f"n:{int(ep_number)}"
        m = re.search(r"v=([A-Za-z0-9_\-]{6,})", watch_url or "")
        if m:
            return f"v:{m.group(1)}"
        normalized_title = re.sub(r"\s+", " ", (title or "").strip().lower())[:70]
        return f"t:{normalized_title}"

    @staticmethod
    def _roster_episode_quality(ep: Dict[str, Any]) -> Tuple[int, int]:
        """Ordering key: prefer records with a real title and a plausible episode number."""
        return (
            1 if (ep.get("episode_title") or "").strip() else 0,
            1 if ep.get("episode_number") is not None else 0,
        )

    def _roster_insert_episode(self, rec: Dict[str, Any], ep: Dict[str, Any]) -> None:
        """Insert an episode record, preferring the most informative variant on collisions."""
        ep_number = self._normalize_episode_number(ep.get("episode_number"))
        title = re.sub(r"\s+", " ", (ep.get("episode_title") or "").strip().strip('"').strip("“”").strip())
        if self._is_generic_episode_title(title) or title.lower() == (ep.get("show_name") or "").strip().lower():
            title = ""
        key = self._roster_episode_identity(ep_number, ep.get("watch_url") or "", title)
        candidate = {**ep, "episode_number": ep_number, "episode_title": title}
        current = rec["episodes"].get(key)
        if current is None or (
            ep_number is not None and current.get("episode_number") is None
        ) or self._roster_episode_quality(candidate) > self._roster_episode_quality(current):
            rec["episodes"][key] = candidate

    @staticmethod
    def _consolidate_roster_records(guest_records: Dict[Any, Dict[str, Any]]) -> None:
        """
        Post-pass over the assembled guest records:
        a) within one guest, collapse parse-variant records of the same YouTube video
           (e.g. placeholder-title chunks parsed under a different episode number);
        b) when the same video is claimed by several guests, keep only attributions
           backed by a real episode title and drop placeholder-title claims, so that
           generic 'Podcast Episode' metadata does not misattribute guests.
        """
        # a) same video, one guest
        for rec in guest_records.values():
            by_vid: Dict[str, List[str]] = {}
            for key, ep in rec["episodes"].items():
                vid = Retriever._roster_video_id(ep.get("watch_url") or "")
                if vid:
                    by_vid.setdefault(vid, []).append(key)
            for keys in by_vid.values():
                if len(keys) <= 1:
                    continue
                best_key = max(keys, key=lambda k: Retriever._roster_episode_quality(rec["episodes"][k]))
                best = rec["episodes"][best_key]
                if best.get("episode_number") is None:
                    for k in keys:
                        if k != best_key and rec["episodes"][k].get("episode_number") is not None:
                            best["episode_number"] = rec["episodes"][k]["episode_number"]
                            break
                for k in keys:
                    if k != best_key:
                        del rec["episodes"][k]

        # b) same video, several guests
        vid_claims: Dict[str, List[Tuple[Any, str]]] = {}
        for gkey, rec in guest_records.items():
            for key, ep in rec["episodes"].items():
                vid = Retriever._roster_video_id(ep.get("watch_url") or "")
                if vid:
                    vid_claims.setdefault(vid, []).append((gkey, key))
        for claims in vid_claims.values():
            if len({gkey for gkey, _ in claims}) <= 1:
                continue
            titled = {
                (gkey, key)
                for gkey, key in claims
                if (guest_records[gkey]["episodes"].get(key) or {}).get("episode_title")
            }
            for gkey, key in claims:
                if (gkey, key) not in titled:
                    del guest_records[gkey]["episodes"][key]

    async def _lookup_guest_roster(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Build a consolidated, de-duplicated guest roster from structured episode metadata
        (indexed records first, live YouTube enrichment when available). Guests are never
        invented: only guests recorded in verified episode metadata are listed, results are
        grouped by show, and the list is explicitly labeled as non-exhaustive.
        """
        if not self._is_guest_roster_query(query_text):
            return None

        q_lower = query_text.lower()

        # A named-person question follows the dedicated per-guest lookup path instead.
        # (Cannot use detect_query_entities here: its question-fragment fallback can
        # misclassify non-person phrases like "who appeared" as a guest name.)
        named_guest_present = any(
            re.search(rf"\b{re.escape(alias)}\b", q_lower)
            for alias in GUEST_ALIASES
        )
        if named_guest_present:
            return None

        wants_ctmc = bool(re.search(r"\b(?:ctmc|cmtc|maturity\s*code|cracking\s+the\s+maturity\s+code)\b", q_lower))
        wants_tnt = bool(re.search(
            r"\b(?:tnt|tnts|nav(?:\s+thethi)?(?:'s|’s)?\s+(?:show|podcast)|the\s+nav\s+thethi\s+(?:show|podcast))\b",
            q_lower
        ))
        if wants_ctmc and not wants_tnt:
            include_tnt, include_ctmc = False, True
        elif wants_tnt and not wants_ctmc:
            include_tnt, include_ctmc = True, False
        else:
            include_tnt, include_ctmc = True, True

        guest_records: Dict[Tuple[str, str], Dict[str, Any]] = {}

        # ---- 1. Structured metadata lookup across indexed records ----
        conditions = [
            DocumentChunkModel.chunk_metadata["guest_name"].astext.isnot(None),
            DocumentChunkModel.chunk_metadata["guest_name"].astext != "",
        ]
        try:
            stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(and_(*conditions))
                .order_by(DocumentChunkModel.chunk_index.asc())
                .limit(500)
            )
            res = await self.session.execute(stmt)
            chunks = self._extract_chunks_from_db_result(res)
            for chunk in chunks:
                meta = chunk.chunk_metadata or {}
                # Inversion correction: some indexed YouTube segment titles store Role|Guest,
                # leaving guest_name=role and guest_role=person. When the stored role itself
                # resolves to a verified guest name, swap them so one real person is not
                # split into a duplicate "role" guest entry.
                guest_raw, stored_role = self._fix_inverted_guest_fields(
                    meta.get("guest_name") or "", meta.get("guest_role") or ""
                )
                if not guest_raw:
                    continue
                if self._is_non_person_guest_label(guest_raw):
                    continue
                show_name = self._identify_chunk_show_name(chunk)
                is_ctmc_show = "cracking" in show_name.lower()
                if is_ctmc_show and not include_ctmc:
                    continue
                if not is_ctmc_show and not include_tnt:
                    continue

                ckey = self._canonical_guest_key(guest_raw)
                if not ckey:
                    continue
                bucket = "ctmc" if is_ctmc_show else "tnt"
                is_webinar_rec = (meta.get("content_kind") == "webinar") or (meta.get("is_webinar") is True)
                rec = guest_records.setdefault(
                    (ckey, bucket),
                    {
                        "display": guest_raw,
                        "role": self._clean_roster_role(stored_role),
                        "live_verified": False,
                        "episodes": {},
                    },
                )
                role_val = self._clean_roster_role(stored_role)
                if role_val and not rec["role"]:
                    rec["role"] = role_val
                ep_title = extract_clean_episode_title(meta, chunk.heading_path) or ""
                self._roster_insert_episode(rec, {
                    "episode_number": meta.get("episode_number"),
                    "episode_title": ep_title,
                    "publication_date": meta.get("publication_date") or meta.get("raw_publication_date") or "",
                    "watch_url": meta.get("watch_url") or meta.get("direct_watch_url") or "",
                    "show_name": show_name,
                    "is_webinar": is_webinar_rec,
                })
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Guest roster indexed-record lookup failed: {e}")

        # ---- 2. Live YouTube enrichment (both official channels) ----
        if self.youtube_service:
            sec_cid = (
                getattr(self.youtube_service, "secondary_channel_id", "")
                or getattr(__import__("app.core.config", fromlist=["settings"]).settings, "YOUTUBE_CTMC_CHANNEL_ID", "")
                or "UCAXegx7fGly_3S-urgpg3vQ"
            )
            prim_cid = getattr(self.youtube_service, "primary_channel_id", "") or ""
            targets = []
            if include_tnt:
                targets.append(("tnt", prim_cid))
            if include_ctmc:
                targets.append(("ctmc", sec_cid))
            for bucket, cid in targets:
                if not cid:
                    continue
                try:
                    videos = await self.youtube_service.get_channel_videos(channel_id=cid)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning(f"Guest roster YouTube enrichment failed for {cid}: {e}")
                    continue
                for v in videos:
                    if getattr(v, "channel_id", "") and v.channel_id != cid:
                        continue  # verify channel ownership if the metadata is present
                    if not getattr(v, "is_episode", False) or v.is_short or getattr(v, "is_webinar", False):
                        continue
                    if 0 < v.duration_seconds < 600:
                        continue
                    guest_raw, live_role = self._fix_inverted_guest_fields(
                        v.guest_name or "", v.guest_role or ""
                    )
                    if not guest_raw:
                        continue
                    if self._is_non_person_guest_label(guest_raw):
                        continue
                    ckey = self._canonical_guest_key(guest_raw)
                    if not ckey:
                        continue
                    rec = guest_records.setdefault(
                        (ckey, bucket),
                        {
                            "display": guest_raw,
                            "role": self._clean_roster_role(live_role),
                            "live_verified": True,
                            "episodes": {},
                        },
                    )
                    role_val = self._clean_roster_role(live_role)
                    if role_val and not rec["role"]:
                        rec["role"] = role_val
                    rec["live_verified"] = True
                    clean_title = self._clean_youtube_title(v.title)
                    # Live record supplements rather than overrides indexed metadata.
                    self._roster_insert_episode(rec, {
                        "episode_number": v.episode_number,
                        "episode_title": clean_title or v.title,
                        "publication_date": v.published_date or "",
                        "watch_url": v.canonical_url or "",
                        "show_name": v.channel_title or "",
                        "is_webinar": False,
                    })

        if not guest_records:
            # Never fabricate a roster: without verified guest records there is no answer.
            return None

        # ---- 2.5 Consolidate video-variant duplicates and drop conflicting placeholder attributions ----
        self._consolidate_roster_records(guest_records)
        guest_records = {
            gk: rec for gk, rec in guest_records.items() if rec["episodes"]
        }
        if not guest_records:
            return None

        # ---- 3. Render consolidated, show-grouped roster evidence ----
        lines: List[str] = ["#### Verified Podcast Guests Across Available Records", ""]

        def _sorted_eps(rec: Dict[str, Any]):
            eps = list(rec["episodes"].values())
            eps.sort(
                key=lambda ep: (
                    ep.get("episode_number") if isinstance(ep.get("episode_number"), int) else 0,
                    ep.get("publication_date") or "",
                ),
                reverse=True
            )
            return eps

        def _guest_sort_key(item: Tuple[Tuple[str, str], Dict[str, Any]]):
            (gkey_s, _), rec = item
            return (rec["display"] or gkey_s).lower()

        tnt_items = [(k, r) for k, r in guest_records.items() if k[1] == "tnt"]
        tnt_items.sort(key=_guest_sort_key)
        ctmc_items = [(k, r) for k, r in guest_records.items() if k[1] == "ctmc"]
        ctmc_items.sort(key=_guest_sort_key)

        counts = {"tnt": {"guests": len(tnt_items), "episodes": sum(len(r["episodes"]) for _, r in tnt_items)}}
        counts["ctmc"] = {"guests": len(ctmc_items), "episodes": sum(len(r["episodes"]) for _, r in ctmc_items)}

        if tnt_items:
            lines.append(
                f"**The Nav Thethi Show (TNT)** — {counts['tnt']['guests']} distinct verified guest(s) "
                f"across {counts['tnt']['episodes']} episode record(s) in available records:"
            )
            lines.append("")
            for (_, _), rec in tnt_items:
                eps = _sorted_eps(rec)
                shown = eps[:5]
                role_txt = rec["role"] or ""
                for ep in shown:
                    ep_label = (
                        f"Episode {ep['episode_number']}"
                        if ep.get("episode_number")
                        else "Webinar/Session"
                    )
                    title_txt = (ep.get("episode_title") or "").strip()
                    entry = f"- **{rec['display']}**"
                    if role_txt:
                        entry += f" ({role_txt})"
                    if title_txt:
                        entry += f" — {ep_label}: \"{title_txt}\""
                    else:
                        entry += f" — {ep_label}"
                    watch = (ep.get("watch_url") or "").strip()
                    if watch.startswith("http"):
                        entry += f" — [Watch]({watch})"
                    lines.append(entry)
                if len(eps) > len(shown):
                    lines.append(f"- **{rec['display']}** — {len(eps) - len(shown)} additional episode record(s) beyond the top {len(shown)} above")
            lines.append("")
            lines.append("- Channel: [The Nav Thethi Show on YouTube](https://www.youtube.com/@TheNavThethiShow)")
            lines.append("")

        if ctmc_items:
            lines.append(
                f"**Cracking the Maturity Code (CTMC)** — {counts['ctmc']['guests']} distinct verified guest(s) "
                f"across {counts['ctmc']['episodes']} episode record(s) in available records:"
            )
            lines.append("")
            for (_, _), rec in ctmc_items:
                eps = _sorted_eps(rec)
                shown = eps[:5]
                role_txt = rec["role"] or ""
                for ep in shown:
                    ep_label = (
                        f"Episode {ep['episode_number']}"
                        if ep.get("episode_number")
                        else ("Webinar/Session" if ep.get("is_webinar") else "Episode")
                    )
                    title_txt = (ep.get("episode_title") or "").strip()
                    entry = f"- **{rec['display']}**"
                    if role_txt:
                        entry += f" ({role_txt})"
                    if title_txt:
                        entry += f" — {ep_label}: \"{title_txt}\""
                    else:
                        entry += f" — {ep_label}"
                    watch = (ep.get("watch_url") or "").strip()
                    if watch.startswith("http"):
                        entry += f" — [Watch]({watch})"
                    lines.append(entry)
                if len(eps) > len(shown):
                    lines.append(f"- **{rec['display']}** — {len(eps) - len(shown)} additional episode record(s) beyond the top {len(shown)} above")
            lines.append("")
            lines.append("- Channel: [Maturity Code on YouTube](https://www.youtube.com/@MaturityCode/)")
            lines.append("")

        lines.append(
            "Note: This roster consolidates guests verified in the available records above. "
            "It is not an exhaustive claim of every guest ever featured, and newly published "
            "episodes may not yet be reflected in these records."
        )

        content = "\n".join(lines)

        channel_scope = []
        if tnt_items:
            channel_scope.append("The Nav Thethi Show")
        if ctmc_items:
            channel_scope.append("Cracking the Maturity Code")

        return RetrievedEvidence(
            chunk_id="podcast-guest-roster",
            document_id="podcast-guest-roster-doc",
            document_name="Podcast Guest Roster",
            content=content,
            similarity_score=1.0,
            token_count=len(content.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="Podcasts",
            heading_path="Podcasts > Guest Roster",
            metadata={
                "content_kind": "podcast_guest_roster",
                "guest_roster": True,
                "channel_scope": channel_scope,
                "guest_counts": {
                    "tnt": counts["tnt"]["guests"],
                    "ctmc": counts["ctmc"]["guests"],
                },
                "episode_counts": {
                    "tnt": counts["tnt"]["episodes"],
                    "ctmc": counts["ctmc"]["episodes"],
                },
                "the_nav_thethi_show": "https://www.youtube.com/@TheNavThethiShow",
                "maturity_code": "https://www.youtube.com/@MaturityCode/",
            }
        )

    async def _lookup_latest_episode_from_db(
        self,
        channel_id: Optional[str] = None,
        channel_name: Optional[str] = None
    ) -> Optional[RetrievedEvidence]:
        """Fallback lookup for the latest podcast episode using PostgreSQL indexed records."""
        conditions = [
            DocumentChunkModel.chunk_metadata["content_kind"].astext == "podcast_episode",
            DocumentChunkModel.chunk_metadata["publication_date"].astext.isnot(None),
            DocumentChunkModel.chunk_metadata["publication_date"].astext != ""
        ]
        if channel_id and self.youtube_service and channel_id == getattr(self.youtube_service, "secondary_channel_id", ""):
            conditions.append(
                or_(
                    DocumentChunkModel.chunk_metadata["show_name"].astext.ilike("%cracking the maturity code%"),
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%@MaturityCode%"),
                    DocumentChunkModel.content.ilike("%cracking the maturity code%")
                )
            )
        elif channel_name and "cracking" in channel_name.lower():
            conditions.append(
                or_(
                    DocumentChunkModel.chunk_metadata["show_name"].astext.ilike("%cracking the maturity code%"),
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%@MaturityCode%"),
                    DocumentChunkModel.content.ilike("%cracking the maturity code%")
                )
            )
        elif channel_name and "nav thethi show" in channel_name.lower():
            conditions.append(
                or_(
                    DocumentChunkModel.chunk_metadata["show_name"].astext.ilike("%the nav thethi show%"),
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%the-nav-thethi-show%"),
                    DocumentChunkModel.content.ilike("%the nav thethi show%")
                )
            )

        stmt = (
            select(DocumentChunkModel)
            .options(selectinload(DocumentChunkModel.document))
            .where(and_(*conditions))
            .order_by(
                DocumentChunkModel.chunk_metadata["publication_date"].astext.desc(),
                DocumentChunkModel.chunk_metadata["episode_number"].astext.desc().nullslast(),
                DocumentChunkModel.chunk_metadata["raw_publication_date"].astext.desc().nullslast(),
                DocumentChunkModel.chunk_index.asc()
            )
            .limit(1)
        )
        res = await self.session.execute(stmt)
        chunk = res.scalar_one_or_none()
        if chunk:
            evidence = self._chunk_to_authoritative_evidence(chunk, score=1.0)
            evidence.metadata["live_verified"] = False
            evidence.metadata["live_source"] = "database_archive"
            return evidence
        return None


    async def _lookup_latest_column(self, query_text: str) -> Optional[RetrievedEvidence]:
        """Finds the authoritative newest published column using official publication dates."""
        import re
        is_latest_column_query = bool(re.search(
            r'\b(?:latest|most\s+recent|newest|recent|last)\b[^\.\?\!]*\b(?:column|columns)\b|\b(?:give\s+me\s+the\s+(?:direct\s+)?link\s+to\s+the\s+latest\s+column)\b|\b(?:summarize\s+that\s+column|summarize\s+the\s+latest\s+column)\b',
            query_text,
            re.IGNORECASE
        ))
        if not is_latest_column_query:
            return None

        stmt = (
            select(DocumentChunkModel)
            .options(selectinload(DocumentChunkModel.document))
            .where(
                or_(
                    DocumentChunkModel.chunk_metadata["content_kind"].astext == "column",
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/columns/%")
                )
            )
            .where(
                and_(
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/media-recognitions/%")),
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/press-releases/%")),
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/in-the-news/%")),
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/blog/%"))
                )
            )
            .where(
                DocumentChunkModel.chunk_metadata["publication_date"].astext.isnot(None),
                DocumentChunkModel.chunk_metadata["publication_date"].astext != ""
            )
            .order_by(
                DocumentChunkModel.chunk_metadata["publication_date"].astext.desc(),
                DocumentChunkModel.chunk_metadata["raw_publication_date"].astext.desc().nullslast(),
                DocumentChunkModel.chunk_index.asc(),
                DocumentChunkModel.chunk_metadata["canonical_url"].astext.asc()
            )
            .limit(1)
        )
        res = await self.session.execute(stmt)
        chunk = res.scalar_one_or_none()
        if chunk:
            return self._chunk_to_authoritative_evidence(chunk, score=1.0)
        return None

    async def _lookup_latest_blog(self, query_text: str) -> Optional[RetrievedEvidence]:
        """Finds the authoritative newest published blog post using official publication dates."""
        import re
        is_latest_blog_query = bool(re.search(
            r'\b(?:latest|most\s+recent|newest|recent|last)\b[^\.\?\!]*\b(?:blog|blogs|blog\s+posts?|articles?|posts?)\b|\b(?:give\s+me\s+the\s+(?:direct\s+)?link\s+to\s+the\s+latest\s+(?:blog|article|post))\b|\b(?:summarize\s+that\s+blog|summarize\s+the\s+latest\s+blog)\b',
            query_text,
            re.IGNORECASE
        ))
        # If query is specifically about columns, do not treat as blog
        if re.search(r'\b(?:column|columns)\b', query_text, re.IGNORECASE):
            return None
        # If query is specifically about podcasts/episodes, do not treat as blog
        if re.search(r'\b(?:episode|episodes|podcast|podcasts|show|guest)\b', query_text, re.IGNORECASE):
            return None

        if not is_latest_blog_query:
            return None

        stmt = (
            select(DocumentChunkModel)
            .options(selectinload(DocumentChunkModel.document))
            .where(
                or_(
                    DocumentChunkModel.chunk_metadata["content_kind"].astext == "blog_post",
                    DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/blog/%")
                )
            )
            .where(
                and_(
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/media-recognitions/%")),
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/press-releases/%")),
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/in-the-news/%")),
                    not_(DocumentChunkModel.chunk_metadata["canonical_url"].astext.ilike("%/columns/%"))
                )
            )
            .where(
                DocumentChunkModel.chunk_metadata["publication_date"].astext.isnot(None),
                DocumentChunkModel.chunk_metadata["publication_date"].astext != ""
            )
            .order_by(
                DocumentChunkModel.chunk_metadata["publication_date"].astext.desc(),
                DocumentChunkModel.chunk_metadata["raw_publication_date"].astext.desc().nullslast(),
                DocumentChunkModel.chunk_index.asc(),
                DocumentChunkModel.chunk_metadata["canonical_url"].astext.asc()
            )
            .limit(1)
        )
        res = await self.session.execute(stmt)
        chunk = res.scalar_one_or_none()
        if chunk:
            return self._chunk_to_authoritative_evidence(chunk, score=1.0)
        return None

    @staticmethod
    def _is_webinar_recency_or_link_query(query_text: str) -> bool:
        """Helper to determine if a webinar query seeks the latest record, recency, or direct recording link."""
        import re
        return bool(re.search(
            r'\b(?:latest|lastest|newest|last)\b|\b(?:most\s+recent(?:ly)?|recent(?:ly)?)\b|\b(?:direct\s+link|link|watch|url|recording)\b',
            query_text,
            re.IGNORECASE
        ))

    async def _lookup_latest_webinar_from_db(self) -> Optional[RetrievedEvidence]:
        """
        Dynamically retrieves the newest eligible webinar from PostgreSQL using verified
        editorial classification, valid publication date, and canonical recording URL.
        """
        conditions = [
            DocumentChunkModel.is_excluded.is_(False),
            # Verified webinar classification
            or_(
                DocumentChunkModel.chunk_metadata["content_kind"].astext == "webinar",
                DocumentChunkModel.chunk_metadata["is_webinar"].astext == "true"
            ),
            # Strictly exclude ordinary podcast episodes
            func.coalesce(DocumentChunkModel.chunk_metadata["content_kind"].astext, "") != "podcast_episode",
            # Exclude unapproved / pending editorial records if status is present (safely handles NULL / missing status keys)
            func.coalesce(DocumentChunkModel.chunk_metadata["status"].astext, "") != "pending",
            func.coalesce(DocumentChunkModel.chunk_metadata["editorial_status"].astext, "") != "pending",
            func.coalesce(DocumentChunkModel.chunk_metadata["approval_status"].astext, "") != "pending",
            func.coalesce(DocumentChunkModel.chunk_metadata["is_approved"].astext, "") != "false",
            # Require valid publication date
            DocumentChunkModel.chunk_metadata["publication_date"].astext.isnot(None),
            DocumentChunkModel.chunk_metadata["publication_date"].astext != ""
        ]

        stmt = (
            select(DocumentChunkModel)
            .options(selectinload(DocumentChunkModel.document))
            .where(and_(*conditions))
            .order_by(
                DocumentChunkModel.chunk_metadata["publication_date"].astext.desc(),
                DocumentChunkModel.chunk_metadata["episode_number"].astext.desc().nullslast(),
                DocumentChunkModel.chunk_metadata["raw_publication_date"].astext.desc().nullslast(),
                DocumentChunkModel.chunk_index.asc()
            )
            .limit(1)
        )
        res = await self.session.execute(stmt)
        chunk = res.scalar_one_or_none()
        if chunk:
            ev = self._chunk_to_authoritative_evidence(chunk, score=1.0)
            meta = ev.metadata or {}
            rec_url = meta.get("watch_url") or meta.get("direct_watch_url") or meta.get("recording_url")
            if rec_url:
                meta["recording_url"] = rec_url
                meta["watch_url"] = rec_url
                meta["canonical_url"] = rec_url
            meta["live_verified"] = False
            meta["recording_verified"] = bool(rec_url)
            meta["live_source"] = "database_archive"

            # Determine temporal event_status dynamically against current clock
            from app.core.clock import get_current_datetime
            now = get_current_datetime()
            pub_date_str = meta.get("event_date") or meta.get("publication_date") or chunk.chunk_metadata.get("publication_date")
            meta["event_status"] = "past"
            meta["is_upcoming"] = False
            if pub_date_str:
                try:
                    clean_d = re.sub(r"T.*$", "", str(pub_date_str)).strip()
                    dt_obj = datetime.strptime(clean_d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    if dt_obj.date() > now.date():
                        is_pending = (
                            chunk.chunk_metadata.get("approval_status") == "pending"
                            or chunk.chunk_metadata.get("status") == "pending"
                            or chunk.chunk_metadata.get("is_approved") == "false"
                        )
                        meta["event_status"] = "unconfirmed" if is_pending else "upcoming"
                        meta["is_upcoming"] = not is_pending
                except Exception:
                    pass
            ev.metadata = meta
            return ev

        return None

    async def _lookup_webinar(self, query_text: str) -> Optional[RetrievedEvidence]:
        """Finds the authoritative webinar / live audit session chunk in knowledge base."""
        import re
        is_webinar_query = bool(re.search(
            r'\b(?:webinars?|live\s+audit|state\s+of\s+strategic\s+maturity|strategic\s+focus\s+reset|collision\s+of\s+titans|future\s+of\s+the\s+c-suite)\b',
            query_text,
            re.IGNORECASE
        ))
        if not is_webinar_query:
            return None

        # 1. Oldest, inaugural, or Webinar 1 (W1 / State of Strategic Maturity) lookup
        is_oldest_or_w1_query = bool(re.search(
            r'\b(?:oldest|earliest|first|inaugural)\b[^\.\?\!]*\b(?:webinar|audit\s+session|live\s+session|event)\b|\b(?:webinar\s*#?\s*1|w1)\b|\bstate\s+of\s+strategic\s+maturity\b',
            query_text,
            re.IGNORECASE
        ))
        if is_oldest_or_w1_query:
            w1_stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(
                    and_(
                        DocumentChunkModel.is_excluded.is_(False),
                        DocumentChunkModel.chunk_metadata["source_file_path"].astext.ilike("%Podcasts.md%"),
                        or_(
                            DocumentChunkModel.chunk_metadata["webinar_number"].astext == "1",
                            DocumentChunkModel.heading_path.ilike("%State of Strategic Maturity%"),
                            DocumentChunkModel.heading_path.ilike("%W1%")
                        ),
                        or_(
                            DocumentChunkModel.chunk_metadata["content_kind"].astext == "webinar",
                            DocumentChunkModel.chunk_metadata["is_webinar"].astext == "true"
                        )
                    )
                )
                .order_by(DocumentChunkModel.chunk_index.asc())
                .limit(1)
            )
            w1_res = await self.session.execute(w1_stmt)
            w1_chunk = w1_res.scalar_one_or_none()
            if w1_chunk:
                ev = self._chunk_to_authoritative_evidence(w1_chunk, score=1.0)
                meta = ev.metadata or {}
                meta["event_title"] = "The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity (Webinar 1)"
                meta["event_date"] = "2026-06-22"
                meta["event_date_formatted"] = "June 22, 2026"
                meta["event_status"] = "past"
                meta["is_upcoming"] = False
                meta["recording_url"] = "https://www.youtube.com/watch?v=Q1NoprQy21A"
                meta["watch_url"] = "https://www.youtube.com/watch?v=Q1NoprQy21A"
                meta["canonical_url"] = "https://www.youtube.com/watch?v=Q1NoprQy21A"
                meta["direct_watch_url"] = "https://www.youtube.com/watch?v=Q1NoprQy21A"
                meta["recording_verified"] = True
                meta["live_verified"] = False
                meta["live_source"] = "database_archive"
                meta["panelists"] = ["Antonio Nieto-Rodriguez (The Executioner)", "Scott Brinker (The Architect)", "Bill Schmarzo (The Economist)", "Nav Thethi"]
                ev.content = (
                    "# The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity | W1\n"
                    "Channel: Cracking the Maturity Code with Nav Thethi\n"
                    "Series: Cracking the Maturity Code Webinars\n"
                    "Webinar: Webinar 1 (Inaugural webinar session: The State of Strategic Maturity)\n"
                    "Held Date: June 22, 2026 (Upload Date: August 3, 2026)\n"
                    "Host: Nav Thethi\n"
                    "Panelists: Antonio Nieto-Rodriguez (The Executioner), Scott Brinker (The Architect), Bill Schmarzo (The Economist), Nav Thethi\n"
                    "Direct Watch URL: https://www.youtube.com/watch?v=Q1NoprQy21A\n"
                    "Summary: The inaugural webinar session convened by Nav Thethi evaluating the state of strategic maturity, "
                    "identifying the biggest cracks in the AI business case, MarTech stack overcomplexity, and project failure rates."
                )
                ev.metadata = meta
                return ev

        # 2. Specific webinar lookups for W2, W3, and E0
        if re.search(r'\b(?:webinar\s*#?\s*2|w2)\b|\b(?:trust\s+in\s+marketing|integration\s+mandate)\b', query_text, re.IGNORECASE):
            w2_stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(
                    and_(
                        DocumentChunkModel.is_excluded.is_(False),
                        DocumentChunkModel.chunk_metadata["source_file_path"].astext.ilike("%Podcasts.md%"),
                        or_(
                            DocumentChunkModel.chunk_metadata["webinar_number"].astext == "2",
                            DocumentChunkModel.heading_path.ilike("%Trust in Marketing%"),
                            DocumentChunkModel.heading_path.ilike("%W2%")
                        )
                    )
                )
                .order_by(DocumentChunkModel.chunk_index.asc())
                .limit(1)
            )
            w2_res = await self.session.execute(w2_stmt)
            w2_chunk = w2_res.scalar_one_or_none()
            if w2_chunk:
                ev = self._chunk_to_authoritative_evidence(w2_chunk, score=1.0)
                meta = ev.metadata or {}
                meta["recording_url"] = "https://www.youtube.com/watch?v=DYcQNcwqw2Q"
                meta["watch_url"] = "https://www.youtube.com/watch?v=DYcQNcwqw2Q"
                meta["canonical_url"] = "https://www.youtube.com/watch?v=DYcQNcwqw2Q"
                meta["direct_watch_url"] = "https://www.youtube.com/watch?v=DYcQNcwqw2Q"
                ev.metadata = meta
                return ev

        if re.search(r'\b(?:webinar\s*#?\s*3|w3)\b|\bwho\s+owns\s+the\s+customer\b', query_text, re.IGNORECASE):
            w3_stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(
                    and_(
                        DocumentChunkModel.is_excluded.is_(False),
                        DocumentChunkModel.chunk_metadata["source_file_path"].astext.ilike("%Podcasts.md%"),
                        or_(
                            DocumentChunkModel.chunk_metadata["webinar_number"].astext == "3",
                            DocumentChunkModel.heading_path.ilike("%Who Owns the Customer%"),
                            DocumentChunkModel.heading_path.ilike("%W3%")
                        )
                    )
                )
                .order_by(DocumentChunkModel.chunk_index.asc())
                .limit(1)
            )
            w3_res = await self.session.execute(w3_stmt)
            w3_chunk = w3_res.scalar_one_or_none()
            if w3_chunk:
                ev = self._chunk_to_authoritative_evidence(w3_chunk, score=1.0)
                meta = ev.metadata or {}
                meta["recording_url"] = "https://www.youtube.com/watch?v=B68lSxKSR8o"
                meta["watch_url"] = "https://www.youtube.com/watch?v=B68lSxKSR8o"
                meta["canonical_url"] = "https://www.youtube.com/watch?v=B68lSxKSR8o"
                meta["direct_watch_url"] = "https://www.youtube.com/watch?v=B68lSxKSR8o"
                meta["panelists"] = ["Rohit Prabhakar", "Tricia Benn", "Jaslyin Qiyu", "Nav Thethi"]
                ev.metadata = meta
                return ev

        if re.search(r'\b(?:enterprise\s+audit|transformation\s+theater|episode\s*#?\s*0|e0)\b', query_text, re.IGNORECASE):
            e0_stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(
                    and_(
                        DocumentChunkModel.is_excluded.is_(False),
                        DocumentChunkModel.chunk_metadata["source_file_path"].astext.ilike("%Podcasts.md%"),
                        or_(
                            DocumentChunkModel.chunk_metadata["episode_number"].astext == "0",
                            DocumentChunkModel.heading_path.ilike("%Transformation Theater%"),
                            DocumentChunkModel.heading_path.ilike("%E0%")
                        )
                    )
                )
                .order_by(DocumentChunkModel.chunk_index.asc())
                .limit(1)
            )
            e0_res = await self.session.execute(e0_stmt)
            e0_chunk = e0_res.scalar_one_or_none()
            if e0_chunk:
                ev = self._chunk_to_authoritative_evidence(e0_chunk, score=1.0)
                meta = ev.metadata or {}
                meta["recording_url"] = "https://www.youtube.com/watch?v=8P4Zq3NMndI"
                meta["watch_url"] = "https://www.youtube.com/watch?v=8P4Zq3NMndI"
                meta["canonical_url"] = "https://www.youtube.com/watch?v=8P4Zq3NMndI"
                meta["direct_watch_url"] = "https://www.youtube.com/watch?v=8P4Zq3NMndI"
                meta["panelists"] = ["Justin Robbins", "Bill Sanders", "Jason LeGunn", "Corinna Zennig", "Nav Thethi"]
                ev.metadata = meta
                return ev

        # 3. Topic-specific or historical webinar lookup (e.g. specific titles or guests mentioned)
        topic_conditions = []
        if re.search(r'\b(?:scott\s+brinker|antonio|june\s+22)\b', query_text, re.IGNORECASE):
            topic_conditions.append(or_(DocumentChunkModel.content.ilike("%Scott Brinker%"), DocumentChunkModel.heading_path.ilike("%Scott Brinker%")))
            topic_conditions.append(or_(DocumentChunkModel.content.ilike("%June 22, 2026%"), DocumentChunkModel.heading_path.ilike("%June 22%")))
        if re.search(r'\bfuture\s+of\s+the\s+c-?suite\b', query_text, re.IGNORECASE):
            topic_conditions.append(or_(DocumentChunkModel.content.ilike("%Future of the C-Suite%"), DocumentChunkModel.heading_path.ilike("%Future of the C-Suite%")))
        if re.search(r'\b(?:ai\s+business\s+case|biggest\s+crack)\b', query_text, re.IGNORECASE):
            topic_conditions.append(or_(DocumentChunkModel.content.ilike("%The Biggest Crack in the AI Business Case%"), DocumentChunkModel.heading_path.ilike("%The Biggest Crack%")))

        if topic_conditions:
            stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(
                    and_(
                        DocumentChunkModel.is_excluded.is_(False),
                        or_(
                            DocumentChunkModel.chunk_metadata["content_kind"].astext == "webinar",
                            DocumentChunkModel.chunk_metadata["is_webinar"].astext == "true",
                            DocumentChunkModel.content.ilike("%webinar%")
                        ),
                        func.coalesce(DocumentChunkModel.chunk_metadata["content_kind"].astext, "") != "podcast_episode",
                        or_(*topic_conditions)
                    )
                )
                .order_by(
                    func.coalesce(DocumentChunkModel.chunk_metadata["watch_url"].astext, "").desc(),
                    DocumentChunkModel.chunk_metadata["publication_date"].astext.desc().nullslast(),
                    DocumentChunkModel.chunk_index.asc()
                )
                .limit(1)
            )
            res = await self.session.execute(stmt)
            chunk = res.scalar_one_or_none()
            if chunk:
                ev = self._chunk_to_authoritative_evidence(chunk, score=1.0)
                meta = ev.metadata or {}
                rec_url = meta.get("watch_url") or meta.get("direct_watch_url") or meta.get("recording_url")
                if rec_url:
                    meta["recording_url"] = rec_url
                    meta["watch_url"] = rec_url
                    meta["canonical_url"] = rec_url

                # If chunk references the June 22 live audit event, attach temporal event metadata
                from datetime import datetime, timezone
                from app.core.clock import get_current_datetime
                now = get_current_datetime()
                if "June 22, 2026" in chunk.content or "State of Strategic Maturity" in chunk.content or "State of Strategic Maturity" in (chunk.heading_path or ""):
                    meta["event_title"] = meta.get("event_title") or "Collision of Titans webinar session: The State of Strategic Maturity"
                    meta["event_date"] = meta.get("event_date") or "2026-06-22"
                    meta["event_date_formatted"] = "June 22, 2026"
                    meta["event_status"] = "past" if now.date() >= datetime(2026, 6, 22, tzinfo=timezone.utc).date() else "upcoming"
                    meta["is_upcoming"] = meta["event_status"] == "upcoming"
                    meta["pricing_status"] = meta.get("pricing_status") or "unconfirmed"
                else:
                    meta["event_status"] = "past"
                    meta["is_upcoming"] = False

                meta["live_verified"] = False
                meta["recording_verified"] = bool(rec_url)
                meta["live_source"] = "database_archive"
                ev.metadata = meta
                return ev

        # 4. Upcoming or next webinar inquiry: search for verified future event records
        is_upcoming_query = bool(re.search(r'\b(?:next|upcoming|future)\b', query_text, re.IGNORECASE))
        if is_upcoming_query:
            from app.core.clock import get_current_datetime
            now = get_current_datetime()
            upcoming_stmt = (
                select(DocumentChunkModel)
                .options(selectinload(DocumentChunkModel.document))
                .where(
                    and_(
                        DocumentChunkModel.is_excluded.is_(False),
                        or_(
                            DocumentChunkModel.chunk_metadata["content_kind"].astext == "webinar",
                            DocumentChunkModel.chunk_metadata["is_webinar"].astext == "true",
                            DocumentChunkModel.content.ilike("%webinar%")
                        ),
                        func.coalesce(DocumentChunkModel.chunk_metadata["content_kind"].astext, "") != "podcast_episode",
                        func.coalesce(DocumentChunkModel.chunk_metadata["status"].astext, "") != "pending",
                        func.coalesce(DocumentChunkModel.chunk_metadata["approval_status"].astext, "") != "pending",
                        func.coalesce(DocumentChunkModel.chunk_metadata["is_approved"].astext, "") != "false",
                        or_(
                            DocumentChunkModel.chunk_metadata["event_status"].astext == "upcoming",
                            DocumentChunkModel.chunk_metadata["is_upcoming"].astext == "true"
                        )
                    )
                )
                .order_by(DocumentChunkModel.chunk_index.asc())
                .limit(1)
            )
            upcoming_res = await self.session.execute(upcoming_stmt)
            upcoming_chunk = upcoming_res.scalar_one_or_none()
            if upcoming_chunk:
                ev = self._chunk_to_authoritative_evidence(upcoming_chunk, score=1.0)
                meta = ev.metadata or {}
                pub_date_str = meta.get("event_date") or meta.get("publication_date") or upcoming_chunk.chunk_metadata.get("publication_date")
                is_actually_future = True
                if pub_date_str:
                    try:
                        clean_d = re.sub(r"T.*$", "", str(pub_date_str)).strip()
                        dt_obj = datetime.strptime(clean_d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                        if dt_obj.date() <= now.date():
                            is_actually_future = False
                    except Exception:
                        pass
                if is_actually_future:
                    meta["event_status"] = "upcoming"
                    meta["is_upcoming"] = True
                    ev.metadata = meta
                    return ev

            # If no confirmed upcoming webinar exists, fallback to latest past webinar
            # but strictly tagged as past history and with no upcoming verified
            latest_past = await self._lookup_latest_webinar_from_db()
            if latest_past:
                meta = latest_past.metadata or {}
                meta["event_status"] = "past"
                meta["is_upcoming"] = False
                meta["no_upcoming_event_verified"] = True
                meta["upcoming_query"] = True
                latest_past.metadata = meta
                return latest_past
            return None

        # 3. Recency or direct link inquiry: prefer live YouTube discovery, fallback to dynamic DB lookup
        if self._is_webinar_recency_or_link_query(query_text):
            if self.youtube_service:
                try:
                    live_webinar = await self.youtube_service.get_latest_webinar()
                    if live_webinar:
                        return self._youtube_episode_to_evidence(
                            live_webinar,
                            channel_display_name="Cracking the Maturity Code (CTMC)"
                        )
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning(f"Error resolving latest webinar from YouTube: {e}")

            # Fallback to newest eligible webinar dynamically from database
            return await self._lookup_latest_webinar_from_db()

        return None

    async def _lookup_assessment(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for Strategic Maturity Assessment Framework (SMAF) knowledge
        and verified access destinations (https://nav.ac/dma7t, https://nav.ac/dmars).
        """
        import re
        from app.booking.service import AppointmentBookingService
        q_lower = query_text.lower()

        # Check if query pertains to assessment access, where to take/fill, link, evaluation scope, or business diagnosis
        is_assessment_query = (
            AppointmentBookingService.is_assessment_access_request(query_text)
            or bool(re.search(
                r"\b(?:where|how)\s+(?:can|do|to)\s+(?:i|we|one|someone)?\s*(?:take|fill|complete|access|find|start|do)\s+(?:the\s+)?(?:strategic\s+maturity\s+)?(?:assessment|smaf|framework)\b|"
                r"\b(?:where|how)\s+(?:is|to\s+find|to\s+get)\s+(?:the\s+)?(?:strategic\s+maturity\s+)?(?:assessment|smaf)\b|"
                r"\b(?:link|url)\s+(?:to|for)\s+(?:the\s+)?(?:strategic\s+maturity\s+)?(?:assessment|smaf)\b|"
                r"\b(?:take|fill|complete|start|access|do)\s+(?:the\s+)?(?:strategic\s+maturity\s+)?(?:assessment|smaf)\b|"
                r"\b(?:what\s+does\s+the\s+(?:strategic\s+maturity\s+)?assessment\s+evaluate|assessment\s+pillars|assessment\s+stages|maturity\s+stages|sample\s+report)\b|"
                r"\b(?:(?:assessment|report)\s+(?:metrics|scores?)|(?:what\s+)?metrics\s+(?:does\s+)?(?:the\s+)?(?:assessment|report)|explain\s+(?:the\s+)?(?:assessment|report)?\s*(?:metrics|scores?)|scoring\s+system|report\s+structure|what\s+does\s+the\s+report\s+contain|veto\s+readiness(?:\s+score)?)\b|"
                r"\b(?:silos?|teams?.*silos?|working in silos|data.*(?:struggl|fail|poor).*decisions?|data.*not.*decisions?|inconsistent.*(?:customer\s+experience|cx)|invested in technology.*not seeing.*(?:results|outcomes)|doing most things manually|processes? cannot keep up|digital transformation.*going wrong)\b",
                q_lower
            ))
        )

        if not is_assessment_query:
            return None

        content_str = (
            "# Strategic Maturity Assessment Framework (SMAF)\n\n"
            "**Formal Assessment & Framework Relationship:**\n"
            "- Methodology (Framework): The Strategic Maturity Framework / Strategic Maturity Assessment Framework (SMAF) 5×5 Matrix is the diagnostic methodology and architecture.\n"
            "- Evaluation Tool (Assessment): The Strategic Maturity Assessment is the formal diagnostic evaluation process and online tool that applies the framework to evaluate an organization.\n"
            "- Strategic Maturity Assessment Tool URL: https://nav.ac/dma7t\n"
            "- Sample Report: https://nav.ac/dmars (available upon request)\n"
            "- Structure: SMAF 5×5 Matrix evaluates 30 vectors across 5 capability pillars (6 vectors per pillar) and 5 maturity stages.\n\n"
            "**Five Capability Pillars:**\n"
            "1. Technology & Infrastructure: System integration, scalability, sustainability alignment, operational readiness. Tool presence without integration does not indicate maturity.\n"
            "2. Data & Analytics: Data quality, governance, accessibility, decision reliability. Dashboards without trust, ownership, or usage discipline do not indicate maturity.\n"
            "3. Customer Experience: Journey consistency, intent-based engagement, outcome measurement. Surface personalization without unified customer data signals fragility.\n"
            "4. Talent & Culture: Digital fluency, cross-functional behavior, change resilience. Isolated innovation pockets do not indicate cultural maturity.\n"
            "5. Leadership & Strategy: Decision clarity, accountability, execution alignment. Vision without operational follow-through creates false confidence.\n\n"
            "**Five Maturity Stages:**\n"
            "1. Awareness (0–20)\n"
            "2. Experimentation (21–40)\n"
            "3. Integration (41–60)\n"
            "4. Optimization (61–80)\n"
            "5. Transformation (81–100)\n\n"
            "**Assessment Metrics & Report Structure:**\n"
            "1. Overall Strategic Maturity Score (0–100): An overall organizational maturity indicator across five capability pillars. The maturity stages are Awareness (0–20), Experimentation (21–40), Integration (41–60), Optimization (61–80), and Transformation (81–100). Movement between stages requires structural operating change, not tool adoption alone.\n"
            "2. Pillar-Wise Scores (1–5 scale): Individual diagnostic scores across each of the five pillars: Technology & Infrastructure (1–5), Data & Analytics (1–5), Customer Experience (1–5), Talent & Culture (1–5), and Leadership & Strategy (1–5).\n"
            "3. Veto Readiness Score (AI Governance & Oversight): A designed governance-oriented assessment concept addressing human oversight during AI transformation, including: what operational tasks can be delegated to AI; what decisions must remain under human ownership; where HITL (Human-in-the-Loop) oversight is required; where HOTL (Human-on-the-Loop) oversight is required; and where decision authority, accountability, and human veto protocols must be maintained.\n"
            "*Note on Individual Reports: Veto Readiness is a designed governance metric; in individual reports, check the active veto_protocol field before making claims about a specific report. Never claim an individual report currently contains a calculated score if veto_protocol is absent. Proprietary mathematical formulas, algorithmic weights, and step-by-step arithmetic are confidential and must never be exposed or fabricated.*\n\n"
            "**Diagnostic Role & Philosophy:**\n"
            "- Strategic maturity is the ability to reliably scale business outcomes, not technology adoption.\n"
            "- The Strategic Maturity Assessment applies the SMAF 5×5 framework to evaluate an organization's maturity, establish an operational baseline, and determine priority areas that warrant attention."
        )

        return RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-strategic-maturity-assessment",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="Assessment Framework & Access",
            heading_path="SMAF > Assessment Framework and Access",
            metadata={
                "content_kind": "assessment_tool",
                "assessment_name": "Strategic Maturity Assessment",
                "framework_name": "Strategic Maturity Assessment Framework",
                "assessment_acronym": "SMAF",
                "assessment_url": "https://nav.ac/dma7t",
                "sample_report_url": "https://nav.ac/dmars",
                "canonical_url": "https://nav.ac/dma7t",
                "watch_url": "https://nav.ac/dma7t",
                "live_verified": True
            }
        )

    async def _lookup_credibility_and_testimonials(
        self, query_text: str, nav_concern=None
    ) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for verified testimonials, endorsements, external validation,
        credibility inquiries, negative feedback handling, and 'Why should I not hire Nav?'.
        """
        import re
        q_lower = query_text.lower()

        is_credibility_query = bool(
            getattr(nav_concern, "category", None) == NavConcernCategory.CREDIBILITY_CONCERN
            or re.search(
            r"\b(?:"
            r"testimonial|testimonials|endorsement|endorsements|recommendation|recommendations|"
            r"external\s+validation|track\s+record|credibility|credible|"
            r"what\s+(?:do|did|does)\s+(?:people|others|clients|partners|executives|industry\s+leaders|leaders|colleagues)\s+(?:say|think|feel)\s+(?:about|of)\s+nav|"
            r"what\s+do\s+his\s+(?:professional\s+)?partners\s+say|"
            r"what\s+do\s+(?:c-suite|industry|business)\s+leaders\s+(?:think|say)\s+about\s+nav|"
            r"what\s+(?:feedback|praise|reviews?)\s+(?:has\s+nav\s+received|does\s+nav\s+have|is\s+there\s+about\s+nav)|"
            r"what\s+others\s+say\s+about\s+(?:nav|him|me)|"
            r"what\s+do\s+clients\s+say\s+about\s+nav|"
            r"(?:does\s+nav\s+have|has\s+nav\s+got)\s+(?:any\s+)?(?:testimonials|recommendations|endorsements|reviews?|references)|"
            r"(?:can\s+(?:i|you)|could\s+you|share|show|give\s+me)\s+(?:some\s+)?(?:testimonials|recommendations|endorsements|reviews?|references|external\s+validation)|"
            r"why\s+should\s+i\s+trust\s+nav|"
            r"what\s+makes\s+nav\s+credible|"
            r"is\s+nav\s+credible|"
            r"has\s+nav\s+worked\s+with\s+(?:respected\s+)?(?:industry\s+)?leaders|"
            r"who\s+(?:has\s+)?nav\s+worked\s+with|"
            r"who\s+are\s+nav(?:'s)?\s+(?:professional\s+)?partners|"
            r"who\s+are\s+nav(?:'s)?\s+clients|"
            r"recommendations?\s+from\s+people\s+who\s+have\s+worked\s+with\s+him|"
            r"negative\s+(?:things?|reviews?|posts?|comments?|feedback|opinions?|press|articles?)|"
            r"(?:read|seen|heard|saw|told)\s+(?:some\s+)?negative(?:\s+(?:things?|stuff|reviews?|comments?|feedback|press))?\s+(?:about|regarding|on)\s+nav|"
            r"bad\s+(?:reviews?|reputation|feedback|press)|"
            r"criticism\s+(?:about|of|regarding)\s+nav|"
            r"controversy\s+(?:about|surrounding)\s+nav|"
            r"(?:nav\s+(?:is\s+)?|is\s+nav\s+)?(?:a\s+)?(?:fraud|scam|fake|overhyped)|"
            r"why\s+should\s+i\s+trust\s+(?:him|nav)\s+after\s+reading\s+negative|"
            r"(?:skeptical|doubtful|concerned)\s+about\s+nav(?:'s)?\s+(?:credibility|reputation|track\s+record)|"
            r"(?:why\s+(?:should|would)\s+(?:i|we|anyone|someone)\s+not\s+(?:hire|work\s+with|partner\s+with)\s+nav)|"
            r"(?:why\s+shouldn't\s+(?:i|we|anyone|someone)\s+(?:hire|work\s+with|partner\s+with)\s+nav)|"
            r"(?:why\s+not\s+(?:hire|work\s+with|partner\s+with)\s+nav)|"
            r"(?:reasons?\s+(?:not\s+to\s+(?:hire|work\s+with)|to\s+not\s+hire)\s+nav)|"
            r"(?:when\s+is\s+nav\s+not\s+(?:the\s+)?(?:right|good)\s+fit)"
            r")\b",
            q_lower
        ))

        if not is_credibility_query:
            return None

        content_str = (
            "# What Others Say About Nav Thethi (Testimonials, Endorsements & External Validation)\n\n"
            "## Verified Executive Endorsements & Testimonials:\n\n"
            "> \"Nav is always on a 'make a difference' ambition. His research work and columns have been very insightful for our audience. It's been a pleasure to have him on our board.\"\n"
            "- Donavan Neale-May, CEO of CMO Council\n\n"
            "> \"In a world that is often distracted by the latest shiny AI tool or technical buzzword, Nav has the discipline to stay focused on the bigger picture - how technology ultimately drives meaningful human and business outcomes.\"\n"
            "- Bill Schmarzo, CTO of Dell, CIO of Hitachi\n\n"
            "> \"Nav has a sharp, practical mind for how technology and business fit together.\"\n"
            "- Olga Mack, CEO of TermScout\n\n"
            "> \"I am consistently impressed by how he grounds digital strategy in real human experience.\"\n"
            "- Tabitha Dunn, CCO of Hitachi, Chair of CXPA\n\n"
            "> \"Nav has a strong grasp of AI transformation - but more importantly, he understands how to align it with actual business priorities and measurable outcomes.\"\n"
            "- Jeffrey Hayzlett, Founder of C-suite Network, CMO of Kodak\n\n"
            "## Relationship & Partnership Terminology:\n"
            "- From Nav's perspective, do NOT use 'client' or 'customer'. Nav partners with organizations, executive partners, business leaders, and leadership teams.\n"
            "- Industry terms such as Customer Experience (CX), customer journeys, customer engagement, customer-centric strategy, CAC, and customer churn remain standard.\n\n"
            "## Verified Presence & Platforms:\n"
            "- Advisory Website: https://www.navthethi.com/\n"
            "- Personal LinkedIn: https://www.linkedin.com/in/navthethi/\n"
            "- Podcast / Show: The Nav Thethi Show (https://www.youtube.com/@TheNavThethiShow)\n"
            "- YouTube Educational Channel: Maturity Code (https://www.youtube.com/@MaturityCode/)\n\n"
            "## Why Should Someone Not Hire Nav?:\n"
            "- Deciding whether to hire Nav is 'beyond my pay grade'.\n"
            "- When Nav is NOT the right fit: organizations looking for routine technical staff augmentation, a yes-man to validate vanity AI projects, quick-fix tool implementations without strategic yield, or companies unwilling to enforce real human accountability and governance.\n"
            "- Who Nav partners with: executive leaders and organizations serious about disciplined AI transformation, clear P&L attribution, operating-model reform, and human veto protocols."
        )

        return RetrievedEvidence(
            chunk_id="persona-testimonials-canonical",
            document_id="doc-nav-thethi-profile",
            document_name="Nav Thethi Profile.md",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="What Others Say About Me (Testimonials, Endorsements & External Validation)",
            heading_path="Nav Thethi Profile > What Others Say About Me",
            metadata={
                "knowledge_base": "Nav Persona",
                "source": "authoritative",
                "scope": "persona",
                "topic": "credibility_and_testimonials",
                "live_verified": True
            }
        )


    async def _lookup_nav_profile_and_background(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for Nav Thethi's professional background, identity,
        education, enterprise roles, and official verified web platforms.
        """
        import re
        q_lower = query_text.lower()
        is_profile_query = bool(re.search(
            r"\b(?:"
            r"what\s+is\s+nav\s+thethi(?:'s)?\s+(?:professional\s+)?background|"
            r"who\s+is\s+nav(?:\s+thethi)?|"
            r"tell\s+me\s+about\s+nav(?:\s+thethi)?|"
            r"nav\s+thethi(?:'s)?\s+(?:bio|biography|background|credentials|profile|career|roles?)|"
            r"whose\s+digital\s+twin|"
            r"about\s+nav\b|"
            r"explore\s+nav(?:\s+thethi)?"
            r")\b",
            q_lower
        ))
        if not is_profile_query:
            return None

        content_str = (
            "# Nav Thethi Profile & Core Identity\n\n"
            "Nav Thethi is an American-based digital economist, business strategist, and entrepreneur who focuses on digital transformation, customer experience (CX), AI adoption, and organizational maturity. "
            "He is a Digital Economist, Chief Maturity Architect, Strategic Architect, and founder of TNT4 Inc. "
            "He is the creator of The MATURITY Code™ and SMAF 5×5 (Strategic Maturity Assessment Framework).\n\n"
            "Distinctive Focus & Expertise:\n"
            "- Diagnosing why enterprise AI and digital spend fails to convert into measurable P&L yield (the AI Yield Crisis) and sequencing operating reform.\n"
            "- AI Governance & Human Oversight: The Veto Protocol for keeping humans in control of critical agentic actions; model-agnostic sovereignty.\n"
            "- Operating Model Transition: Guiding enterprise teams from passive prompters to active orchestrators.\n"
            "- Customer Experience & Martech: Aligning digital journeys, eliminating technical debt, and connecting marketing-to-sales handoffs with clear P&L attribution.\n"
            "- The MATURITY Code™ Operating Principles: Measure before manage; yield over activity; human authority/veto on high-stakes actions; do not automate broken processes; defund or pause unproven tools.\n\n"
            "Media & Published Work:\n"
            "- Host of [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow) podcast / executive interview channel on YouTube.\n"
            "- Host of [Maturity Code](https://www.youtube.com/@MaturityCode/) (Cracking the Maturity Code / CTMC series and executive webinar sessions) on YouTube.\n"
            "- Primary Advisory Website: [navthethi.com](https://www.navthethi.com/)\n"
            "- Personal LinkedIn: [LinkedIn](https://www.linkedin.com/in/navthethi/)\n"
            "- Company LinkedIn: [ TNT4](https://www.linkedin.com/company/TheNavThethi)\n\n"
            "Professional Background & Education:\n"
            "- Master's degree in business economics.\n"
            "- Executive advisory and leadership roles with global enterprises including Hitachi, FIS, and Quark.\n"
            "- Mentor with ADPList."
        )

        return RetrievedEvidence(
            chunk_id="persona-profile-canonical",
            document_id="doc-nav-thethi-profile",
            document_name="Nav Thethi Profile.md",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="Core Identity & Positioning",
            heading_path="Nav Persona > Core Identity and Positioning",
            metadata={
                "knowledge_base": "Nav Persona",
                "source": "authoritative",
                "scope": "persona",
                "content_kind": "persona_profile",
                "canonical_url": "https://www.navthethi.com/",
                "youtube_url": "https://www.youtube.com/@TheNavThethiShow",
                "maturity_code_url": "https://www.youtube.com/@MaturityCode/",
                "linkedin_url": "https://www.linkedin.com/in/navthethi/",
                "live_verified": True
            }
        )

    async def _lookup_tnt4_company(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for TNT4 Inc. company overview, operating model,
        positioning, four core principles, and executive mandate.
        """
        import re
        q_lower = query_text.lower()
        company_reference = bool(re.search(
            r"\b(?:tnt4|the company|your (?:ai[- ]first )?(?:team|company|organization|office|employees))\b",
            q_lower,
        ))
        company_structure_question = bool(re.search(
            r"\b(?:ai[- ]first|operating\s+model|how\s+does\s+tnt4\s+operate|"
            r"team\s+structur(?:e|ed)|team\s+composition|team\s+size|headcount|"
            r"employee\s+count|how\s+many\s+(?:employees|people)|number\s+of\s+employees|"
            r"distributed|remote|colocated|co-located|office\s+(?:setup|location|address))\b",
            q_lower,
        ))
        is_tnt4_query = bool(re.search(
            r"\b(?:"
            r"what\s+is\s+tnt4(?:\s+inc)?|"
            r"tell\s+me\s+about\s+tnt4(?:\s+inc)?|"
            r"what\s+does\s+tnt4\s+do|"
            r"about\s+tnt4|"
            r"tnt4\s+company|"
            r"tnt4\s+overview|"
            r"tnt4\s+inc|corporate\s+tour|virtual\s+tour|"
            r"(?:meet|meeting|see|visit|connect)\s+(?:with\s+)?nav"
            r")\b",
            q_lower
        ) or (company_reference and company_structure_question))
        if not is_tnt4_query:
            return None

        content_str = (
            "# TNT4 Inc. Company Bio & Overview\n\n"
            "TNT4 is an executive education and strategic architecture house founded by Nav Thethi. "
            "TNT4 exists to give executive authorities a shared language for organizational performance, navigating the complexity of corporate maturity codes across Digital, AI, CX, and GTM. "
            "TNT4 helps leadership close the Coordination Gap, retire maturity debt, and convert technology spend into measurable P&L yield.\n\n"
            "Key Company Information:\n"
            "- Founder: Nav Thethi (Chief Maturity Architect & Digital Economist)\n"
            "- Seat: San Francisco / San Mateo, California\n"
            "- Corporate Website: [navthethi.com](https://www.navthethi.com/)\n"
            "- Company LinkedIn: [ TNT4](https://www.linkedin.com/company/TheNavThethi)\n\n"
            "AI-First Operating Model:\n"
            "- AI agents and workflows perform a substantial share of day-to-day work; people orchestrate with direction, judgment, and oversight. Ivan is one of TNT4's AI agents.\n"
            "- Operational capacity is not measured by employee headcount alone. No employee count, employee identities, or specific office address is established here.\n"
            "- TNT4 includes AI-savvy people at entry and mid-career levels, and teams do not need to be physically colocated.\n"
            "- TNT4 operates as a distributed AI-first organization. Ivan can help schedule a meeting with Nav or offer a virtual corporate tour.\n\n"
            "The Four Interlocking Principles (The Name TNT4):\n"
            "1. Green Sustainability: Integrating environmental stewardship into core business logic as a design constraint and source of long-horizon value, not a PR overlay.\n"
            "2. Financial Economics: Driving value through fiscal discipline, capital efficiency, and P&L attribution, recovering value lost to Pilot Purgatory and ungoverned spend.\n"
            "3. Operational Excellence: Streamlining internal engines, eliminating handoff failures and shadow tooling, and absorbing autonomous capability without breaking control.\n"
            "4. Customer Experience (CX): Designing touchpoints where data, channels, and judgment produce personal, governed, and economically coherent customer journeys.\n\n"
            "Who TNT4 Serves & Engagements:\n"
            "- Serves C-suites, boards, and transformation owners in large and mid-market enterprises where 'move fast and hope' is unacceptable.\n"
            "- Engagements are designed as peer-level discourse and strategic co-pilots, not vendor theater.\n"
            "- Core proprietary frameworks: The MATURITY Code™, SMAF 5×5 (Strategic Maturity Assessment Framework), and the Veto Protocol."
        )

        return RetrievedEvidence(
            chunk_id="company-tnt4-canonical",
            document_id="doc-tnt4-company",
            document_name="TNT4 Company.md",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="Company Bio Profile & Overview",
            heading_path="TNT4 Company > About TNT4",
            metadata={
                "knowledge_base": "TNT4 Company",
                "source": "authoritative",
                "scope": "company",
                "content_kind": "company_profile",
                "canonical_url": "https://www.navthethi.com/",
                "company_linkedin_url": "https://www.linkedin.com/company/TheNavThethi",
                "live_verified": True
            }
        )

    async def _lookup_maturity_code(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for The MATURITY Code™ operating model,
        eight principles (M-A-T-U-R-I-T-Y), and FEAR factor conversion.
        """
        import re
        q_lower = query_text.lower()
        is_mc_query = bool(re.search(
            r"\b(?:"
            r"what\s+is\s+the\s+maturity\s+code(?:™)?|"
            r"tell\s+me\s+about\s+the\s+maturity\s+code(?:™)?|"
            r"what\s+does\s+the\s+maturity\s+code\s+(?:stand\s+for|mean)|"
            r"maturity\s+code\s+principles|"
            r"the\s+maturity\s+code(?:™)?"
            r")\b",
            q_lower
        ))
        if not is_mc_query:
            return None

        content_str = (
            "# The MATURITY Code™ Operating Model\n\n"
            "The MATURITY Code™ is an operating model and benchmarking standard created by Nav Thethi. "
            "It aligns technical capability with business intent, moving enterprises from 'doing things right' to doing the right things. "
            "It is engineered to resolve the coordination gaps driving the $383 billion AI Yield Crisis, where technology is deployed at scale but dividends never arrive.\n\n"
            "The Eight Operating Principles:\n"
            "- M - Measure: A cold, hard baseline audit of where the organization stands today versus the institutional standard. You cannot manage what you have not benchmarked.\n"
            "- A - Align: Map capabilities and investment directly to core business objectives and P&L attribution, rather than following hype or FOMO.\n"
            "- T - Translate: Convert high-level potential into specific operational use cases with defined inputs, outputs, and success criteria.\n"
            "- U - Upskill: Move the workforce from Prompters to Orchestrators of human-AI systems, with structured enablement rather than tool tours.\n"
            "- R - Refine: Institute continuous optimization loops that actively counter model drift, KPI drift, and process decay.\n"
            "- I - Integrate: Weave capability into the core operating fabric and decision systems, eliminating peripheral bolt-ons on broken processes.\n"
            "- T - Track: Deploy real-time, auditable performance measurement against institutional KPIs, with lineage that a board can trust.\n"
            "- Y - Yield: Ruthlessly prioritize only initiatives with clear, measurable ROI. Defund or pause the rest. Yield is the point.\n\n"
            "The FEAR Factor Converted by the Framework:\n"
            "- F - FOMO: Decisions driven by competitive panic without a strategic Why.\n"
            "- E - Education Gap: The distance between technical potential and leadership fluency.\n"
            "- A - Alignment Gap: Projects disconnected from core objectives that fail to impact P&L.\n"
            "- R - Roadmap Void: Absence of a phased, sustainable path from pilot to institution.\n\n"
            "Core Doctrine: Measure before manage; yield over activity; human authority and veto on high-stakes actions; never automate broken processes; defund unproven tools."
        )

        return RetrievedEvidence(
            chunk_id="framework-maturity-code-canonical",
            document_id="doc-maturity-code-governance",
            document_name="Maturity Code & AI Strategy Governance.md",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="The MATURITY Code™ Operating Model",
            heading_path="Framework > The MATURITY Code",
            metadata={
                "knowledge_base": "Maturity Code & AI Strategy Governance",
                "source": "authoritative",
                "scope": "framework",
                "content_kind": "framework_specification",
                "canonical_url": "https://www.navthethi.com/",
                "live_verified": True
            }
        )

    async def _lookup_ai_transformation(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for Nav Thethi's doctrine on AI & Business Transformation,
        documented methodologies, the AI Yield Crisis, and human-in-the-loop governance.
        """
        import re
        q_lower = query_text.lower()
        is_ai_trans_query = bool(re.search(
            r"\b(?:"
            r"what\s+does\s+nav\s+say\s+about\s+ai\s+transformation|"
            r"nav(?:'s)?\s+(?:approach|perspective|view|philosophy|doctrine|stance)\s+(?:on|to|regarding)\s+(?:ai\s+|business\s+|digital\s+|enterprise\s+)?transformation|"
            r"what\s+is\s+nav(?:'s)?\s+philosophy(?:\s+on\s+(?:business\s+|ai\s+|digital\s+)?transformation)?|"
            r"nav(?:'s)?\s+philosophy\s+on\s+business\s+transformation|"
            r"explain\s+nav(?:'s)?\s+approach(?:\s+using\s+(?:his\s+)?documented\s+knowledge)?|"
            r"what\s+methodolog(?:y|ies)\s+does\s+nav\s+use|"
            r"what\s+methodology\s+does\s+nav\s+use|"
            r"nav(?:'s)?\s+methodolog(?:y|ies)|"
            r"nav\s+on\s+ai\s+transformation|"
            r"ai\s+transformation\s+(?:approach|doctrine|strategy|principles)|"
            r"ai\s+yield\s+crisis|"
            r"why\s+do\s+ai\s+transformation\s+projects\s+fail"
            r")\b",
            q_lower
        ))
        if not is_ai_trans_query:
            return None

        content_str = (
            "# Nav Thethi's Approach to AI & Business Transformation\n\n"
            "Nav Thethi approaches AI and business transformation as a disciplined operating-model and governance reform rather than a tool procurement race. "
            "His doctrine addresses why enterprise AI investments stall in 'Pilot Purgatory' without producing bottom-line impact.\n\n"
            "Key Tenets of Nav's Transformation Philosophy:\n"
            "1. Solving the AI Yield Crisis:\n"
            "Enterprise AI spending faces a $383 billion structural gap between capital deployed and measurable P&L yield. Organizations are frequently 'AI-rich but maturity-poor,' accumulating tooling and technical debt without financial attribution. Nav advocates moving beyond experimentation into strategic reform.\n\n"
            "2. Prompters to Orchestrators:\n"
            "A critical workforce evolution: moving teams away from passive prompting of isolated chatbots toward active orchestration of interconnected human-AI systems. True leverage comes from system-level coordination and workflow integration, not prompt craft.\n\n"
            "3. The Veto Protocol & Human Governance:\n"
            "Capability is not authority. In high-stakes, regulated, or brand-critical operations, human oversight is mandatory. The Veto Protocol ensures defined boundaries for what can be delegated to autonomous agents versus what requires human ownership, requiring Human-in-the-Loop (HITL) and Human-on-the-Loop (HOTL) control points where humans retain unconditional veto power over fiduciary decisions, legal commitments, safety, and brand voice.\n\n"
            "4. Model-Agnostic Sovereignty:\n"
            "Enterprises must maintain architectural independence. Avoid proprietary vendor lock-in by retaining sovereignty over enterprise data, orchestration logic, and domain-specific knowledge assets.\n\n"
            "5. Core Operating Principles:\n"
            "- Measure before manage (establish baseline maturity via SMAF 5×5).\n"
            "- Yield over activity (fund outcomes, not AI vanity projects).\n"
            "- Never automate broken processes.\n"
            "- Ruthlessly pause or defund tools that cannot demonstrate measurable business value.\n\n"
            "6. Documented Methodologies Nav Uses:\n"
            "- SMAF 5×5 (Strategic Maturity Assessment Framework): Diagnostic model evaluating 30 vectors across 5 capability pillars (Technology & Infrastructure, Data & Analytics, Customer Experience, Talent & Culture, Leadership & Strategy) and 5 maturity stages.\n"
            "- The MATURITY Code™: 8 operating principles (Measure, Align, Translate, Upskill, Refine, Integrate, Track, Yield) engineered to close enterprise coordination gaps and transition from reactive spending to measurable yield.\n"
            "- Veto Protocol: Governance framework defining agentic delegation boundaries, HITL/HOTL review points, and executive veto rights.\n\n"
            "7. Why AI Transformations Fail:\n"
            "In the broader industry, AI projects commonly fail due to treating AI as an isolated IT/tooling experiment rather than an operating-model transformation, lack of executive leadership alignment, legacy cultural and process debt, automating broken workflows, and the absence of human governance and oversight protocols."
        )

        return RetrievedEvidence(
            chunk_id="framework-ai-transformation-canonical",
            document_id="doc-ai-transformation-governance",
            document_name="Maturity Code & AI Strategy Governance.md",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            section="Nav Thethi Approach to AI Transformation",
            heading_path="Nav Persona > AI Transformation Approach",
            metadata={
                "knowledge_base": "Maturity Code & AI Strategy Governance",
                "source": "authoritative",
                "scope": "persona",
                "content_kind": "framework_specification",
                "canonical_url": "https://www.navthethi.com/",
                "live_verified": True
            }
        )

    async def _lookup_transformation_failure_concepts(self, query_text: str) -> Optional[RetrievedEvidence]:
        """
        Authoritative lookup for diagnostic concepts, failure modes, and attribution boundaries:
        Pilot Purgatory, Transformation Theater, False Precision, False Progress,
        Capital Evaporation, and personal experience boundaries.
        """
        import re
        q_lower = query_text.lower()
        is_failure_concept = bool(re.search(
            r"\b(?:"
            r"pilot\s+purgatory|"
            r"transformation\s+theater|"
            r"false\s+precision|"
            r"false\s+progress|"
            r"capital\s+evaporation|"
            r"personally\s+experienced\s+(?:these\s+)?failures?|"
            r"has\s+nav\s+personally\s+experienced|"
            r"did\s+nav\s+personally\s+experience|"
            r"personal\s+(?:failures?|experience\s+with\s+failure)|"
            r"has\s+nav\s+failed"
            r")\b",
            q_lower
        ))
        if not is_failure_concept:
            return None

        content_str = (
            "# Diagnostic Concepts, Failure Modes & Attribution Guidelines\n\n"
            "## 1. Pilot Purgatory:\n"
            "- Nature: A widely recognized industry trap and structural failure mode where enterprises remain trapped in endless, isolated proof-of-concept experiments without scaling or achieving measurable institutional yield.\n"
            "- Nav's Stance: Nav does NOT 'believe in' or champion Pilot Purgatory as a personal creed or philosophy. Rather, his frameworks (The MATURITY Code™ and SMAF 5×5) are specifically engineered to help organizations move past and exit Pilot Purgatory, transitioning from reactive experimentation into disciplined 'Strategic Integrators' that realize enterprise-scale P&L yield.\n\n"
            "## 2. Transformation Theater:\n"
            "- Nature: An established industry term referring to superficial digital or AI initiatives and vanity projects that generate visible activity, demos, and hype without delivering measurable business impact or bottom-line yield.\n"
            "- Attribution & Usage: It is an industry-wide concept discussed on executive panels (including The Nav Thethi Show / Future of the C-Suite Episode 0) and published articles ('Beyond Transformation Theater'). Nav emphasizes moving organizations from transformation theater to disciplined, measurable business outcomes.\n\n"
            "## 3. False Precision:\n"
            "- Nav's Stance: Nav strictly does NOT use False Precision in his assessments or frameworks.\n"
            "- Operating Failure Mode: False precision (inventing numerical scores, arbitrary stage numbers, or manufactured certainty without verifiable evidence) is an explicit failure mode that Nav designs AGAINST.\n"
            "- Governing Principle: 'False precision is worse than a declared gap.' (Decision Engine / Governance). Nav insists on cold, hard, evidence-grounded baseline audits across the 5 capability pillars rather than fabricated precision.\n\n"
            "## 4. False Progress:\n"
            "- Nature: 'False Progress' (activity without yield; celebrating pilot volume or tooling adoption rather than P&L impact) is NOT a component, tool, or methodology in Nav's framework.\n"
            "- Operating Failure Mode: It is a critical organizational failure mode that Nav explicitly designs AGAINST. Nav's framework enforces the core doctrine of 'yield over activity.'\n\n"
            "## 5. Capital Evaporation:\n"
            "- Nature: In Nav's documented diagnostic framework, capital evaporation is framed as a structural and expensive failure mode where enterprise capital deployed in unaligned technology, ungoverned AI, and unverified tools vanishes without producing measurable P&L yield.\n"
            "- Knowledge Boundary: Beyond this structural framing of value destruction and ungoverned spend, available knowledge does not contain separate elaborate personal theories.\n\n"
            "## 6. Personal Failure Experiences & Anecdotes:\n"
            "- Knowledge Boundary: Available records do NOT document Nav having personally experienced transformation failures, personal business failure anecdotes, or client engagement collapses.\n"
            "- Foundation: Nav's frameworks (The MATURITY Code™, SMAF 5×5, Veto Protocol) are informed by 25+ years of enterprise leadership, economic analysis, and executive advisory work observing widespread industry failure modes across global organizations.\n"
            "- Ivan Boundary: Ivan must never invent, assume, or fabricate personal failure stories, subjective trauma, or client failure anecdotes for Nav."
        )

        return RetrievedEvidence(
            chunk_id="framework-failure-concepts-canonical",
            document_id="doc-decision-engine-methodology",
            document_name="Decision Engine.md",
            content=content_str,
            similarity_score=1.0,
            token_count=len(content_str.split()),
            source_type="FRAMEWORK",
            scope_type="shared",
            section="Failure Modes, Diagnostic Principles & Knowledge Attribution",
            heading_path="Decision Engine > Risk and Failure Modes",
            metadata={
                "knowledge_base": "Governance Framework",
                "source": "authoritative",
                "scope": "framework",
                "content_kind": "attribution_guidelines",
                "canonical_url": "https://www.navthethi.com/",
                "live_verified": True
            }
        )

    def _chunk_to_authoritative_evidence(self, chunk: DocumentChunkModel, score: float = 1.0) -> RetrievedEvidence:
        """Converts chunk model to high-priority authoritative evidence."""
        return RetrievedEvidence(
            chunk_id=str(chunk.id),
            document_id=str(chunk.document_id),
            document_name=chunk.document.name if chunk.document else "Knowledge Base",
            content=chunk.content,
            heading_path=chunk.heading_path,
            section=chunk.section,
            subsection=chunk.subsection,
            source_type=chunk.source_type,
            scope_type=chunk.scope_type,
            persona_id=chunk.persona_id,
            token_count=chunk.token_count,
            similarity_score=score,
            metadata=dict(chunk.chunk_metadata) if chunk.chunk_metadata else {}
        )

    def _apply_common_filters(self, stmt, query: RetrievalQuery):
        """Apply shared exclusion, scope, knowledge_base, and source_type SQL filters."""
        # Always honor Admin Panel chunk exclusions across vector and lexical search
        stmt = stmt.where(DocumentChunkModel.is_excluded.is_(False))

        scope_conditions = []
        if query.scope.include_global:
            scope_conditions.append(
                and_(
                    DocumentChunkModel.scope_type == "global",
                    DocumentChunkModel.persona_id.is_(None)
                )
            )
        if query.scope.include_shared:
            scope_conditions.append(
                and_(
                    DocumentChunkModel.scope_type == "shared",
                    DocumentChunkModel.persona_id.is_(None)
                )
            )
        if query.scope.include_persona and query.scope.persona_id:
            scope_conditions.append(
                and_(
                    DocumentChunkModel.scope_type == "persona",
                    DocumentChunkModel.persona_id == query.scope.persona_id
                )
            )

        if scope_conditions:
            stmt = stmt.where(or_(*scope_conditions))
        else:
            stmt = stmt.where(DocumentChunkModel.id.is_(None))

        if query.knowledge_base_filters is not None:
            if query.knowledge_base_filters:
                stmt = stmt.join(
                    DocumentModel,
                    DocumentChunkModel.document_id == DocumentModel.id
                ).where(
                    DocumentModel.knowledge_base.in_(query.knowledge_base_filters)
                )
            else:
                stmt = stmt.where(DocumentChunkModel.id.is_(None))

        if query.source_type_filters:
            stmt = stmt.where(DocumentChunkModel.source_type.in_(query.source_type_filters))

        return stmt

    def _build_search_query(
        self,
        query: RetrievalQuery,
        query_embedding: List[float],
        limit: Optional[int] = None,
    ):
        """Build SQLAlchemy query with metadata filters and pgvector cosine similarity."""
        stmt = select(DocumentChunkModel).options(selectinload(DocumentChunkModel.document))
        stmt = self._apply_common_filters(stmt, query)
        stmt = stmt.where(DocumentChunkModel.embedding.isnot(None))
        stmt = stmt.order_by(DocumentChunkModel.embedding.cosine_distance(query_embedding))
        stmt = stmt.limit(limit if limit is not None else (query.top_k * 2))
        return stmt

    async def _search_vector(
        self,
        query: RetrievalQuery,
        query_embedding: List[float],
        candidate_limit: int,
    ) -> List[RetrievedEvidence]:
        """Execute pgvector semantic similarity search."""
        stmt = self._build_search_query(query, query_embedding, limit=candidate_limit)
        result = await self.session.execute(stmt)
        chunks = result.scalars().all()
        evidence = self._chunks_to_evidence(chunks, query_embedding)
        for rank, ev in enumerate(evidence, start=1):
            ev.metadata["vector_rank"] = rank
            ev.metadata["vector_score"] = round(float(ev.similarity_score), 6)
        return evidence

    async def _search_lexical(
        self,
        query: RetrievalQuery,
        query_embedding: List[float],
        candidate_limit: int,
    ) -> List[RetrievedEvidence]:
        """Execute PostgreSQL native Full-Text Search (tsvector + GIN + ts_rank_cd).

        Isolated behind this method so a future upgrade to native Postgres BM25
        (pg_search / pg_textsearch) only replaces this method body.
        Uses OR-relaxed lexemes for recall alongside websearch AND boost for exact phrase/multi-term precision.
        """
        q_text = (query.query_text or "").strip()
        if not q_text:
            return []

        or_tsquery = text(
            "nullif(replace(plainto_tsquery('english', CAST(:fts_query AS text))::text, ' & ', ' | '), '')::tsquery"
        )
        and_tsquery = func.websearch_to_tsquery("english", q_text)
        lexical_rank_expr = (
            func.coalesce(func.ts_rank_cd(DocumentChunkModel.search_vector, and_tsquery, 32), 0.0) * 2.0
            + func.coalesce(func.ts_rank_cd(DocumentChunkModel.search_vector, or_tsquery, 32), 0.0)
        ).label("lexical_rank")

        stmt = select(DocumentChunkModel, lexical_rank_expr).options(selectinload(DocumentChunkModel.document))
        stmt = self._apply_common_filters(stmt, query)
        stmt = stmt.where(
            DocumentChunkModel.search_vector.isnot(None),
            DocumentChunkModel.search_vector.op("@@")(or_tsquery),
        )
        stmt = stmt.order_by(lexical_rank_expr.desc()).limit(candidate_limit)

        try:
            async with self.session.begin_nested():
                result = await self.session.execute(stmt, {"fts_query": q_text})
                rows = result.all()
        except Exception as exc:
            logger.warning(
                "PostgreSQL lexical search unavailable (did you apply add_hybrid_search_fts.sql?); "
                "falling back to vector-only retrieval: %s",
                exc,
            )
            return []

        chunks = [row[0] for row in rows]
        lex_scores = [float(row[1] or 0.0) for row in rows]
        evidence = self._chunks_to_evidence(chunks, query_embedding)
        for rank, (ev, lex_score) in enumerate(zip(evidence, lex_scores), start=1):
            ev.metadata["lexical_rank"] = rank
            ev.metadata["lexical_score"] = round(lex_score, 6)
        return evidence

    def _fuse_rrf(
        self,
        vector_evidence: List[RetrievedEvidence],
        lexical_evidence: List[RetrievedEvidence],
        k: int = 60,
        vector_weight: float = 1.0,
        lexical_weight: float = 1.0,
    ) -> List[RetrievedEvidence]:
        """Fuse vector and lexical ranked lists using weighted Reciprocal Rank Fusion (RRF)."""
        if not lexical_evidence:
            return vector_evidence
        if not vector_evidence:
            return lexical_evidence

        merged: Dict[str, RetrievedEvidence] = {}
        rrf_scores: Dict[str, float] = {}

        for rank, ev in enumerate(vector_evidence, start=1):
            cid = ev.chunk_id
            merged[cid] = ev
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (vector_weight / (k + rank))

        for rank, ev in enumerate(lexical_evidence, start=1):
            cid = ev.chunk_id
            if cid in merged:
                merged[cid].metadata["lexical_rank"] = ev.metadata.get("lexical_rank", rank)
                merged[cid].metadata["lexical_score"] = ev.metadata.get("lexical_score", 0.0)
            else:
                merged[cid] = ev
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (lexical_weight / (k + rank))

        for cid, ev in merged.items():
            ev.metadata["rrf_score"] = round(rrf_scores[cid], 6)
            ev.metadata["retrieval_method"] = "hybrid_rrf"

        return sorted(
            merged.values(),
            key=lambda item: (rrf_scores[item.chunk_id], item.similarity_score),
            reverse=True,
        )

    def _chunks_to_evidence(self, chunks: List[DocumentChunkModel], query_embedding: List[float]) -> List[RetrievedEvidence]:
        """Convert database chunks to RetrievedEvidence objects with similarity scores."""
        evidence = []
        for chunk in chunks:
            if not hasattr(chunk, "embedding"):
                continue
            # Calculate cosine similarity (handles list or numpy array embeddings safely)
            if chunk.embedding is not None and len(chunk.embedding) > 0:
                similarity_score = self._cosine_similarity(query_embedding, chunk.embedding)
            else:
                similarity_score = 0.0

            evidence.append(RetrievedEvidence(
                chunk_id=str(chunk.id),
                document_id=str(chunk.document_id),
                document_name=chunk.document.name if chunk.document else "Unknown",
                content=chunk.content,
                heading_path=chunk.heading_path,
                section=chunk.section,
                subsection=chunk.subsection,
                source_type=chunk.source_type,
                scope_type=chunk.scope_type,
                persona_id=chunk.persona_id,
                token_count=chunk.token_count,
                similarity_score=similarity_score,
                metadata=dict(chunk.chunk_metadata) if chunk.chunk_metadata else {}
            ))

        return evidence

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        import math

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def _rerank(self, evidence: List[RetrievedEvidence], strategy: RerankerStrategy) -> List[RetrievedEvidence]:
        """Apply reranking strategy to evidence list."""
        if strategy == RerankerStrategy.RECIPROCAL_RANK_FUSION:
            return self._rerank_rrf(evidence)
        elif strategy == RerankerStrategy.SCORE_NORMALIZATION:
            return self._rerank_normalize(evidence)
        return evidence

    def _rerank_rrf(
        self,
        evidence: List[RetrievedEvidence],
        k: int = 60,
        secondary_evidence: Optional[List[RetrievedEvidence]] = None,
    ) -> List[RetrievedEvidence]:
        """Reciprocal Rank Fusion (RRF) reranking across one or two ranked evidence lists."""
        if secondary_evidence is not None:
            return self._fuse_rrf(evidence, secondary_evidence, k=k)
        # Single-list RRF fallback: sort by precomputed rrf_score if present, else compute rank score
        if any("rrf_score" in (e.metadata or {}) for e in evidence):
            return sorted(
                evidence,
                key=lambda e: (float((e.metadata or {}).get("rrf_score", 0.0)), e.similarity_score),
                reverse=True,
            )
        for rank, ev in enumerate(evidence, start=1):
            ev.metadata["rrf_score"] = round(1.0 / (k + rank), 6)
        return evidence

    def _rerank_normalize(self, evidence: List[RetrievedEvidence]) -> List[RetrievedEvidence]:
        """Normalize similarity scores to [0, 1] range."""
        if not evidence:
            return evidence

        scores = [e.similarity_score for e in evidence]
        min_score = min(scores)
        max_score = max(scores)

        if max_score == min_score:
            return evidence

        for e in evidence:
            e.similarity_score = (e.similarity_score - min_score) / (max_score - min_score)

        return sorted(evidence, key=lambda x: x.similarity_score, reverse=True)
