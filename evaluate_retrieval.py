"""Standalone script to run retrieval evaluation and generate report."""

import asyncio
import json
from datetime import datetime, UTC, timezone
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.evaluator import RetrievalEvaluator
from app.retrieval.evaluation_dataset import EVALUATION_DATASET
from app.retrieval.schemas import EvaluationReport


async def run_evaluation():
    """Run the complete retrieval evaluation and generate report."""

    print("=" * 80)
    print("Retrieval Evaluation Framework")
    print("=" * 80)
    print(f"Dataset size: {len(EVALUATION_DATASET)} queries")
    print(f"Starting evaluation at {datetime.now(timezone.utc).isoformat()}")
    print()

    # Create async engine
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        # Initialize evaluator
        embedding_service = get_embedding_service()
        evaluator = RetrievalEvaluator(session, embedding_service)

        # Run evaluation
        print("Running evaluation against dataset...")
        report = await evaluator.evaluate_dataset(EVALUATION_DATASET, top_k=10)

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

        # Print detailed failures
        if report.failures:
            print("=" * 80)
            print("DETAILED FAILURES")
            print("=" * 80)
            print()

            for i, failure in enumerate(report.failures, 1):
                print(f"{i}. Query: {failure.query.query_text}")
                print(f"   Expected Document: {failure.query.expected_document}")
                print(f"   Expected Section: {failure.query.expected_section or 'N/A'}")
                print(f"   Category: {failure.failure_category}")
                print(f"   Notes: {failure.failure_notes}")
                if failure.retrieved_at_k10:
                    print(f"   Top Retrieved: {failure.retrieved_at_k10[0].document_name}")
                    print(f"   Top Score: {failure.retrieved_at_k10[0].similarity_score:.4f}")
                else:
                    print(f"   Top Retrieved: None")
                print()

        # Print category breakdown
        print("=" * 80)
        print("CATEGORY BREAKDOWN")
        print("=" * 80)
        print()

        # Group by query category
        category_groups = {}
        for result in report.results:
            cat = result.query.query_category or "uncategorized"
            if cat not in category_groups:
                category_groups[cat] = []
            category_groups[cat].append(result)

        for category, results in sorted(category_groups.items()):
            total = len(results)
            successes = sum(1 for r in results if r.found_at_rank_k10 is not None)
            print(f"{category}: {successes}/{total} ({successes/total*100:.1f}%)")
        print()

        # Save detailed report to JSON
        report_path = f"retrieval_evaluation_report_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report.model_dump(mode='json'), f, indent=2, default=str)

        print(f"Detailed report saved to: {report_path}")
        print()

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(run_evaluation())
