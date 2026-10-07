from typing import List, Optional, Dict, Any
from sqlalchemy import select, or_, and_, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.embeddings import BaseEmbeddingService
from app.retrieval.schemas import (
    RetrievalQuery,
    RetrievalScope,
    RetrievedEvidence,
    RetrievalResult,
    RerankerStrategy
)
from app.core.logging import logger


class Retriever:
    """Retrieval engine for semantic search with metadata filtering."""

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: BaseEmbeddingService
    ):
        self.session = session
        self.embedding_service = embedding_service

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
        fallback_reason = None

        # Keep the former scope/source-type search as a compatibility fallback
        # when topic routing selects bases that contain no usable evidence.
        if query.knowledge_base_filters and not evidence:
            fallback_reason = "no_usable_evidence_in_selected_knowledge_bases"
            fallback_query = query.model_copy(update={"knowledge_base_filters": None})
            evidence = await self._retrieve_evidence(fallback_query, query_embedding)

        return RetrievalResult(
            query=query.query_text,
            evidence=evidence,
            total_found=len(evidence),
            retrieval_metadata={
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
                "knowledge_base_fallback_used": fallback_reason is not None,
                "knowledge_base_fallback_reason": fallback_reason,
                "reranked": query.rerank
            }
        )

    async def _retrieve_evidence(
        self,
        query: RetrievalQuery,
        query_embedding: List[float]
    ) -> List[RetrievedEvidence]:
        """Run filtered vector search and prepare evidence for response generation."""
        stmt = self._build_search_query(query, query_embedding)
        result = await self.session.execute(stmt)
        chunks = result.scalars().all()

        evidence = self._chunks_to_evidence(chunks, query_embedding)
        if query.rerank and len(evidence) > 1:
            evidence = self._rerank(evidence, RerankerStrategy.RECIPROCAL_RANK_FUSION)
        if query.min_score is not None:
            evidence = [e for e in evidence if e.similarity_score >= query.min_score]
        return evidence[:query.top_k]

    def _build_search_query(self, query: RetrievalQuery, query_embedding: List[float]):
        """Build SQLAlchemy query with metadata filters and vector similarity."""
        stmt = select(DocumentChunkModel).options(selectinload(DocumentChunkModel.document))

        # Build scope filters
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
            # If no scopes selected, return empty result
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

        # Apply source_type filters if provided
        if query.source_type_filters:
            stmt = stmt.where(DocumentChunkModel.source_type.in_(query.source_type_filters))

        # Order by cosine distance (similarity search)
        stmt = stmt.order_by(
            DocumentChunkModel.embedding.cosine_distance(query_embedding)
        )

        # Limit for performance (we'll apply top_k in Python)
        stmt = stmt.limit(query.top_k * 2)  # Fetch more for reranking

        return stmt

    def _chunks_to_evidence(self, chunks: List[DocumentChunkModel], query_embedding: List[float]) -> List[RetrievedEvidence]:
        """Convert database chunks to RetrievedEvidence objects with similarity scores."""
        evidence = []
        for chunk in chunks:
            # Calculate cosine similarity (1 - cosine_distance)
            if chunk.embedding:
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
                metadata=chunk.chunk_metadata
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

    def _rerank_rrf(self, evidence: List[RetrievedEvidence], k: int = 60) -> List[RetrievedEvidence]:
        """
        Reciprocal Rank Fusion (RRF) reranking.

        For now, this is a placeholder. In a full implementation,
        RRF would combine scores from multiple retrieval signals.
        """
        # Placeholder: maintain current order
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
