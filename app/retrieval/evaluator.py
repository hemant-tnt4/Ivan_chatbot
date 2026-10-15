"""Retrieval evaluation engine for assessing retrieval quality."""

import asyncio
from datetime import datetime, timezone, UTC
from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession

from app.retrieval.embeddings import BaseEmbeddingService
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import (
    EvaluationQuery,
    EvaluationResult,
    EvaluationMetrics,
    EvaluationReport,
    RetrievalQuery,
    RetrievalScope,
    RetrievedEvidence,
)


class RetrievalEvaluator:
    """Evaluates retrieval quality against a labeled dataset."""

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: BaseEmbeddingService
    ):
        self.session = session
        self.embedding_service = embedding_service
        self.retriever = Retriever(session, embedding_service)

    async def evaluate_dataset(
        self,
        dataset: List[EvaluationQuery],
        top_k: int = 10
    ) -> EvaluationReport:
        """
        Evaluate retrieval against the entire dataset.

        Args:
            dataset: List of evaluation queries with expected results
            top_k: Maximum number of results to retrieve per query

        Returns:
            EvaluationReport with metrics and detailed results
        """
        results = []
        failures = []

        for query in dataset:
            result = await self._evaluate_single_query(query, top_k)
            results.append(result)

            if result.found_at_rank_k10 is None:
                failures.append(result)

        metrics = self._calculate_metrics(results)

        return EvaluationReport(
            metrics=metrics,
            results=results,
            failures=failures,
            generated_at=datetime.now(timezone.utc).isoformat()
        )

    async def _evaluate_single_query(
        self,
        query: EvaluationQuery,
        top_k: int
    ) -> EvaluationResult:
        """
        Evaluate a single query against the retriever.

        Args:
            query: Evaluation query with expected results
            top_k: Number of results to retrieve

        Returns:
            EvaluationResult with retrieval performance data
        """
        # Map KB name to scope configuration based on actual ingestion metadata
        # From ingestion/loader.py KB_CLASSIFICATION_MAP:
        # Note: Evaluation queries typically target specific KBs, so we use the scope
        # that matches the actual stored metadata. Global Rules are stored with global scope,
        # but STRATEGIC intent queries can also include shared scope.
        KB_SCOPE_MAP = {
            "Nav Persona": {
                "include_global": False,
                "include_shared": False,
                "include_persona": True,
                "persona_id": "nav"
            },
            "Global Rules": {
                "include_global": True,
                "include_shared": True,  # STRATEGIC intent includes both
                "include_persona": False,
                "persona_id": None
            },
            # All other KBs are shared scope with persona_id=null
            "SMAF Framework": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            },
            "Governance Framework": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            },
            "Company": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            },
            "Digital Transformation": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            },
            "Media": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            },
            "Podcasts": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            },
            "Website Export": {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            }
        }

        # Determine scope based on expected_knowledge_base
        scope_config = KB_SCOPE_MAP.get(
            query.expected_knowledge_base,
            {
                "include_global": False,
                "include_shared": True,
                "include_persona": False,
                "persona_id": None
            }
        )

        # Build retrieval query with KB filter and correct scope
        retrieval_query = RetrievalQuery(
            query_text=query.query_text,
            top_k=top_k,
            knowledge_base_filters=[query.expected_knowledge_base] if query.expected_knowledge_base else None,
            scope=RetrievalScope(
                include_global=scope_config["include_global"],
                include_shared=scope_config["include_shared"],
                include_persona=scope_config["include_persona"],
                persona_id=scope_config["persona_id"]
            ),
            min_score=0.0  # Don't filter by score for evaluation
        )

        # Execute retrieval
        retrieval_result = await self.retriever.retrieve(retrieval_query)

        # Extract top-5 and top-10 results
        retrieved_at_k5 = retrieval_result.evidence[:5]
        retrieved_at_k10 = retrieval_result.evidence[:10]

        # Find where expected document appears
        found_at_rank_k5 = self._find_rank(
            retrieved_at_k5,
            query.expected_document,
            query.expected_section,
            query.expected_subsection,
            query.expected_chunk_id
        )
        found_at_rank_k10 = self._find_rank(
            retrieved_at_k10,
            query.expected_document,
            query.expected_section,
            query.expected_subsection,
            query.expected_chunk_id
        )

        # Categorize failure if not found
        failure_category = None
        failure_notes = None
        if found_at_rank_k10 is None:
            failure_category, failure_notes = self._categorize_failure(
                query,
                retrieved_at_k10
            )

        return EvaluationResult(
            query=query,
            retrieved_at_k5=retrieved_at_k5,
            retrieved_at_k10=retrieved_at_k10,
            found_at_rank_k5=found_at_rank_k5,
            found_at_rank_k10=found_at_rank_k10,
            failure_category=failure_category,
            failure_notes=failure_notes
        )

    def _find_rank(
        self,
        retrieved: List[RetrievedEvidence],
        expected_document: str,
        expected_section: Optional[str] = None,
        expected_subsection: Optional[str] = None,
        expected_chunk_id: Optional[str] = None
    ) -> Optional[int]:
        """
        Find the rank (1-indexed) where expected result appears.

        Args:
            retrieved: List of retrieved evidence
            expected_document: Expected document name
            expected_section: Optional expected section
            expected_subsection: Optional expected subsection
            expected_chunk_id: Optional expected chunk ID

        Returns:
            Rank (1-indexed) if found, None otherwise
        """
        for i, evidence in enumerate(retrieved, start=1):
            # Check chunk ID first if provided (most specific)
            if expected_chunk_id and evidence.chunk_id == expected_chunk_id:
                return i

            # Check document match
            if evidence.document_name == expected_document:
                # If section/subsection specified, check those too
                if expected_section and evidence.section != expected_section:
                    continue
                if expected_subsection and evidence.subsection != expected_subsection:
                    continue
                return i

        return None

    def _categorize_failure(
        self,
        query: EvaluationQuery,
        retrieved: List[RetrievedEvidence]
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Categorize retrieval failure by analyzing the query and results.

        Args:
            query: The evaluation query that failed
            retrieved: The retrieved results (likely wrong or empty)

        Returns:
            Tuple of (failure_category, failure_notes)
        """
        if not retrieved:
            return "no_results", "No chunks retrieved"

        # Check if expected document exists in results at all
        document_names = [e.document_name for e in retrieved]
        if query.expected_document not in document_names:
            # Check for similar document names (KB routing issue)
            similar_docs = [
                name for name in document_names
                if query.expected_document.lower() in name.lower() or
                   name.lower() in query.expected_document.lower()
            ]
            if similar_docs:
                return "kb_routing", f"Expected {query.expected_document}, found {similar_docs}"

            # Check if the query contains specific terminology
            if any(word in query.query_text.lower() for word in ["what is", "who is", "define"]):
                return "terminology", "Definition-style query failed"

            # Check for names/entities
            if any(word[0].isupper() for word in query.query_text.split() if len(word) > 2):
                return "names_entities", "Named entity query failed"

            # Check for acronyms
            if any(len(word) <= 4 and word.isupper() for word in query.query_text.split()):
                return "acronyms", "Acronym query failed"

            # Check for numbers
            if any(char.isdigit() for char in query.query_text):
                return "numerical", "Numerical query failed"

            return "kb_routing", f"Expected document {query.expected_document} not in results"

        # Document found but wrong section/subsection
        for evidence in retrieved:
            if evidence.document_name == query.expected_document:
                if query.expected_section and evidence.section != query.expected_section:
                    return "chunking", f"Wrong section: expected {query.expected_section}, got {evidence.section}"
                if query.expected_subsection and evidence.subsection != query.expected_subsection:
                    return "chunking", f"Wrong subsection: expected {query.expected_subsection}, got {evidence.subsection}"

        # Document found but ranked too low
        rank = document_names.index(query.expected_document) + 1
        if rank > 10:
            return "ranking", f"Document found at rank {rank}, beyond top-10"

        return "semantic_mismatch", "Semantic mismatch between query and content"

    def _calculate_metrics(self, results: List[EvaluationResult]) -> EvaluationMetrics:
        """
        Calculate overall evaluation metrics.

        Args:
            results: List of evaluation results

        Returns:
            EvaluationMetrics with calculated metrics
        """
        total_queries = len(results)

        # Recall@5 and Recall@10
        recall_at_5 = sum(1 for r in results if r.found_at_rank_k5 is not None) / total_queries
        recall_at_10 = sum(1 for r in results if r.found_at_rank_k10 is not None) / total_queries

        # Mean Reciprocal Rank (MRR)
        reciprocal_ranks = []
        for result in results:
            rank = result.found_at_rank_k10
            if rank is not None:
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
        mrr = sum(reciprocal_ranks) / total_queries

        # Average similarity score of top result
        top_scores = []
        for result in results:
            if result.retrieved_at_k10:
                top_scores.append(result.retrieved_at_k10[0].similarity_score)
        avg_similarity_score = sum(top_scores) / len(top_scores) if top_scores else 0.0

        # Failure categories
        failure_categories: Dict[str, int] = {}
        for result in results:
            if result.failure_category:
                failure_categories[result.failure_category] = failure_categories.get(result.failure_category, 0) + 1

        return EvaluationMetrics(
            total_queries=total_queries,
            recall_at_5=recall_at_5,
            recall_at_10=recall_at_10,
            mrr=mrr,
            avg_similarity_score=avg_similarity_score,
            failure_categories=failure_categories
        )
