"""Standalone script to run retrieval evaluation with KB filters."""

import asyncio
import json
from datetime import datetime, UTC, timezone
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.evaluation_dataset import EVALUATION_DATASET
from app.retrieval.schemas import EvaluationReport, EvaluationResult, EvaluationMetrics, RetrievalQuery, RetrievalScope, RetrievedEvidence


async def run_evaluation():
    """Run the complete retrieval evaluation and generate report."""

    print("=" * 80)
    print("Retrieval Evaluation Framework (with KB filters)")
    print("=" * 80)
    print(f"Dataset size: {len(EVALUATION_DATASET)} queries")
    print(f"Starting evaluation at {datetime.now(timezone.utc).isoformat()}")
    print()

    # Create async engine
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Initialize retriever directly
        from app.retrieval.retriever import Retriever
        embedding_service = get_embedding_service()
        retriever = Retriever(session, embedding_service)

        results = []
        failures = []

        for query in EVALUATION_DATASET:
            # Build retrieval query with KB filter if specified
            kb_filters = [query.expected_knowledge_base] if query.expected_knowledge_base else None

            retrieval_query = RetrievalQuery(
                query_text=query.query_text,
                top_k=10,
                knowledge_base_filters=kb_filters,
                scope=RetrievalScope(
                    include_global=True,
                    include_shared=True,
                    include_persona=True,
                    persona_id="nav"
                ),
                min_score=0.0
            )

            # Execute retrieval
            retrieval_result = await retriever.retrieve(retrieval_query)

            # Extract top-5 and top-10 results
            retrieved_at_k5 = retrieval_result.evidence[:5]
            retrieved_at_k10 = retrieval_result.evidence[:10]

            # Find where expected document appears
            found_at_rank_k5 = find_rank(
                retrieved_at_k5,
                query.expected_document,
                query.expected_section,
                query.expected_subsection,
                query.expected_chunk_id
            )
            found_at_rank_k10 = find_rank(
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
                failure_category, failure_notes = categorize_failure(
                    query,
                    retrieved_at_k10
                )

            result = EvaluationResult(
                query=query,
                retrieved_at_k5=retrieved_at_k5,
                retrieved_at_k10=retrieved_at_k10,
                found_at_rank_k5=found_at_rank_k5,
                found_at_rank_k10=found_at_rank_k10,
                failure_category=failure_category,
                failure_notes=failure_notes
            )
            results.append(result)

            if found_at_rank_k10 is None:
                failures.append(result)

        # Calculate metrics
        total_queries = len(results)
        recall_at_5 = sum(1 for r in results if r.found_at_rank_k5 is not None) / total_queries
        recall_at_10 = sum(1 for r in results if r.found_at_rank_k10 is not None) / total_queries

        reciprocal_ranks = []
        for result in results:
            rank = result.found_at_rank_k10
            if rank is not None:
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
        mrr = sum(reciprocal_ranks) / total_queries

        top_scores = []
        for result in results:
            if result.retrieved_at_k10:
                top_scores.append(result.retrieved_at_k10[0].similarity_score)
        avg_similarity_score = sum(top_scores) / len(top_scores) if top_scores else 0.0

        failure_categories = {}
        for result in results:
            if result.failure_category:
                failure_categories[result.failure_category] = failure_categories.get(result.failure_category, 0) + 1

        metrics = EvaluationMetrics(
            total_queries=total_queries,
            recall_at_5=recall_at_5,
            recall_at_10=recall_at_10,
            mrr=mrr,
            avg_similarity_score=avg_similarity_score,
            failure_categories=failure_categories
        )

        report = EvaluationReport(
            metrics=metrics,
            results=results,
            failures=failures,
            generated_at=datetime.now(timezone.utc).isoformat()
        )

        # Print summary
        print()
        print("=" * 80)
        print("EVALUATION REPORT")
        print("=" * 80)
        print()
        print(f"Total Queries: {report.metrics.total_queries}")
        print(f"Recall@5: {report.metrics.recall_at_5:.4f} ({report.metrics.recall_at_5 * 100:.2f}%)")
        print(f"Recall@10: {report.metrics.recall_at_10:.4f} ({report.metrics.recall_at_10 * 100:.2f}%)")
        print(f"MRR: {report.metrics.mrr:.4f}")
        print(f"Avg Similarity Score: {report.metrics.avg_similarity_score:.4f}")
        print()
        print("Failure Categories:")
        for category, count in sorted(report.metrics.failure_categories.items(), key=lambda x: x[1], reverse=True):
            print(f"  {category}: {count}")
        print()
        print(f"Total Failures: {len(report.failures)}")
        print(f"Success Rate: {(1 - len(report.failures) / report.metrics.total_queries) * 100:.2f}%")
        print()

        # Save detailed report to JSON
        report_path = f"retrieval_evaluation_report_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report.model_dump(mode='json'), f, indent=2, default=str)

        print(f"Detailed report saved to: {report_path}")
        print()

    await engine.dispose()


def find_rank(
    retrieved,
    expected_document,
    expected_section=None,
    expected_subsection=None,
    expected_chunk_id=None
):
    """Find the rank where expected result appears."""
    for i, evidence in enumerate(retrieved, start=1):
        if expected_chunk_id and evidence.chunk_id == expected_chunk_id:
            return i
        if evidence.document_name == expected_document:
            if expected_section and evidence.section != expected_section:
                continue
            if expected_subsection and evidence.subsection != expected_subsection:
                continue
            return i
    return None


def categorize_failure(query, retrieved):
    """Categorize retrieval failure."""
    if not retrieved:
        return "no_results", "No chunks retrieved"

    document_names = [e.document_name for e in retrieved]
    if query.expected_document not in document_names:
        similar_docs = [
            name for name in document_names
            if query.expected_document.lower() in name.lower() or
               name.lower() in query.expected_document.lower()
        ]
        if similar_docs:
            return "kb_routing", f"Expected {query.expected_document}, found {similar_docs}"
        return "kb_routing", f"Expected document {query.expected_document} not in results"

    for evidence in retrieved:
        if evidence.document_name == query.expected_document:
            if query.expected_section and evidence.section != query.expected_section:
                return "chunking", f"Wrong section: expected {query.expected_section}, got {evidence.section}"
            if query.expected_subsection and evidence.subsection != query.expected_subsection:
                return "chunking", f"Wrong subsection: expected {query.expected_subsection}, got {evidence.subsection}"

    rank = document_names.index(query.expected_document) + 1
    if rank > 10:
        return "ranking", f"Document found at rank {rank}, beyond top-10"

    return "semantic_mismatch", "Semantic mismatch between query and content"


if __name__ == "__main__":
    asyncio.run(run_evaluation())
