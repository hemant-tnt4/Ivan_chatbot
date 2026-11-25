#!/usr/bin/env python3
"""Standalone RAGAS + Hybrid Search evaluation harness for IVAN.

Run in an isolated uv virtualenv so ragas dependencies never collide with the main Docker image:

    uv venv .venv-eval
    uv pip install --python .venv-eval ragas openai asyncpg sqlalchemy pgvector pydantic-settings httpx python-dotenv

Examples:
    # 1. Quick 3-query smoke test (vector-only baseline, retrieval metrics only)
    .venv-eval/bin/python eval_ragas.py --mode baseline --retrieval-only --limit 3 --out baseline_smoke.json

    # 2. Full 28-query vector-only baseline (Context Recall + Context Precision + Faithfulness)
    .venv-eval/bin/python eval_ragas.py --mode baseline --out baseline_scores.json

    # 3. Full 28-query Hybrid Search run (after applying add_hybrid_search_fts.sql)
    .venv-eval/bin/python eval_ragas.py --mode hybrid --out hybrid_scores.json

    # 4. Side-by-side comparison report
    .venv-eval/bin/python eval_ragas.py --compare baseline_scores.json hybrid_scores.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _safe_mean(values: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return round(statistics.mean(clean), 4) if clean else None


def _keyword_hit_rate(contexts: List[str], keywords: List[str]) -> float:
    if not keywords:
        return 1.0
    blob = "\n".join(contexts).lower()
    hits = sum(1 for kw in keywords if kw.lower() in blob)
    return round(hits / len(keywords), 4)


def _compare_reports(baseline_path: str, candidate_path: str) -> None:
    with open(baseline_path, "r", encoding="utf-8") as f:
        base = json.load(f)
    with open(candidate_path, "r", encoding="utf-8") as f:
        cand = json.load(f)

    b_sum = base.get("summary", {})
    c_sum = cand.get("summary", {})

    print("\n================ RAGAS A/B COMPARISON ================")
    print(f"Baseline : {baseline_path} (mode={base.get('mode')}, n={base.get('total_samples')})")
    print(f"Candidate: {candidate_path} (mode={cand.get('mode')}, n={cand.get('total_samples')})\n")

    metrics = [
        ("context_recall", "Context Recall"),
        ("context_precision", "Context Precision"),
        ("faithfulness", "Faithfulness"),
        ("keyword_hit_at_5", "Keyword Hit@5"),
        ("avg_retrieval_ms", "Avg Retrieval Latency (ms)"),
    ]
    print(f"{'Metric':<28} {'Baseline':>10} {'Hybrid':>10} {'Delta':>10}")
    print("-" * 62)
    for key, label in metrics:
        bv = b_sum.get(key)
        cv = c_sum.get(key)
        if bv is None and cv is None:
            continue
        b_str = f"{bv:.4f}" if isinstance(bv, (int, float)) else "n/a"
        c_str = f"{cv:.4f}" if isinstance(cv, (int, float)) else "n/a"
        if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
            d = cv - bv
            d_str = f"{d:+.4f}"
        else:
            d_str = "n/a"
        print(f"{label:<28} {b_str:>10} {c_str:>10} {d_str:>10}")

    # Per-category breakdown
    b_rows = {r["id"]: r for r in base.get("samples", [])}
    c_rows = {r["id"]: r for r in cand.get("samples", [])}
    categories = sorted({r["category"] for r in cand.get("samples", [])})
    print("\n--- Per-Category Context Recall & Precision ---")
    print(f"{'Category':<18} {'Recall Base':>12} {'Recall Hyb':>12} {'Prec Base':>11} {'Prec Hyb':>11}")
    print("-" * 68)
    for cat in categories:
        b_cat = [r for r in base.get("samples", []) if r["category"] == cat]
        c_cat = [r for r in cand.get("samples", []) if r["category"] == cat]
        br = _safe_mean([r.get("context_recall") for r in b_cat])
        cr = _safe_mean([r.get("context_recall") for r in c_cat])
        bp = _safe_mean([r.get("context_precision") for r in b_cat])
        cp = _safe_mean([r.get("context_precision") for r in c_cat])
        fmt = lambda x: f"{x:.3f}" if x is not None else "  n/a"
        print(f"{cat:<18} {fmt(br):>12} {fmt(cr):>12} {fmt(bp):>11} {fmt(cp):>11}")

    # Biggest movers (by average of recall + precision)
    diffs: List[Tuple[float, str, str, float, float]] = []
    for sid, cr in c_rows.items():
        br = b_rows.get(sid)
        if not br:
            continue
        b_avg = _safe_mean([br.get("context_recall"), br.get("context_precision")]) or 0.0
        c_avg = _safe_mean([cr.get("context_recall"), cr.get("context_precision")]) or 0.0
        diffs.append((round(c_avg - b_avg, 4), sid, cr["query"][:58], b_avg, c_avg))

    diffs.sort(key=lambda x: x[0], reverse=True)
    improved = [d for d in diffs if d[0] > 0.001][:5]
    regressed = [d for d in reversed(diffs) if d[0] < -0.001][:5]

    if improved:
        print("\nTop Improved Queries:")
        for delta, sid, q, bv, cv in improved:
            print(f"  + {sid} ({delta:+.3f}: {bv:.3f} -> {cv:.3f}) | {q}")
    if regressed:
        print("\nRegressed Queries (Investigate):")
        for delta, sid, q, bv, cv in regressed:
            print(f"  - {sid} ({delta:+.3f}: {bv:.3f} -> {cv:.3f}) | {q}")
    print("======================================================\n")


def _build_scope(scope_str: str):
    from app.retrieval.schemas import RetrievalScope

    s = (scope_str or "shared").lower()
    if s == "persona":
        return RetrievalScope(include_global=False, include_shared=False, include_persona=True, persona_id="nav")
    if s == "all":
        return RetrievalScope(include_global=True, include_shared=True, include_persona=True, persona_id="nav")
    if s == "global":
        return RetrievalScope(include_global=True, include_shared=True, include_persona=False, persona_id=None)
    return RetrievalScope(include_global=False, include_shared=True, include_persona=False, persona_id=None)


class RagasJudge:
    """Compatibility wrapper supporting RAGAS v0.4+ collections API and v0.2/v0.3 legacy API."""

    def __init__(self, api_key: str, base_url: str, judge_model: str):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.judge_model = judge_model
        self.api_mode = "unknown"
        self.context_recall = None
        self.context_precision = None
        self.faithfulness = None
        self._init_metrics()

    def _init_metrics(self) -> None:
        from ragas.llms import llm_factory

        judge_llm = llm_factory(self.judge_model, provider="openai", client=self.client)
        try:
            # RAGAS v0.4+ recommended collections API
            from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

            self.context_recall = ContextRecall(llm=judge_llm)
            self.context_precision = ContextPrecision(llm=judge_llm)
            self.faithfulness = Faithfulness(llm=judge_llm)
            self.api_mode = "v0.4_collections"
            return
        except ImportError:
            pass

        # Fallback for RAGAS v0.2 / v0.3
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall

        self.context_recall = LLMContextRecall(llm=judge_llm)
        self.context_precision = LLMContextPrecisionWithReference(llm=judge_llm)
        self.faithfulness = Faithfulness(llm=judge_llm)
        self.api_mode = "legacy_single_turn"

    async def score_sample(
        self,
        *,
        query: str,
        reference: str,
        retrieved_contexts: List[str],
        response: Optional[str] = None,
    ) -> Dict[str, Optional[float]]:
        if not retrieved_contexts:
            return {
                "context_recall": 0.0,
                "context_precision": 0.0,
                "faithfulness": 0.0 if response is not None else None,
            }

        async def _safe_call(coro) -> Optional[float]:
            try:
                res = await coro
                val = getattr(res, "value", res)
                return round(float(val), 4) if val is not None and not math.isnan(float(val)) else None
            except Exception as exc:
                print(f"    [warn] RAGAS metric error: {exc}", file=sys.stderr)
                return None

        if self.api_mode == "v0.4_collections":
            rec_task = _safe_call(
                self.context_recall.ascore(
                    user_input=query,
                    retrieved_contexts=retrieved_contexts,
                    reference=reference,
                )
            )
            prec_task = _safe_call(
                self.context_precision.ascore(
                    user_input=query,
                    retrieved_contexts=retrieved_contexts,
                    reference=reference,
                )
            )
            if response is not None:
                faith_task = _safe_call(
                    self.faithfulness.ascore(
                        user_input=query,
                        response=response,
                        retrieved_contexts=retrieved_contexts,
                    )
                )
                rec, prec, faith = await asyncio.gather(rec_task, prec_task, faith_task)
            else:
                rec, prec = await asyncio.gather(rec_task, prec_task)
                faith = None
            return {"context_recall": rec, "context_precision": prec, "faithfulness": faith}

        from ragas.dataset_schema import SingleTurnSample

        sample = SingleTurnSample(
            user_input=query,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
            response=response or "",
        )
        rec_task = _safe_call(self.context_recall.single_turn_ascore(sample))
        prec_task = _safe_call(self.context_precision.single_turn_ascore(sample))
        if response is not None:
            faith_task = _safe_call(self.faithfulness.single_turn_ascore(sample))
            rec, prec, faith = await asyncio.gather(rec_task, prec_task, faith_task)
        else:
            rec, prec = await asyncio.gather(rec_task, prec_task)
            faith = None
        return {"context_recall": rec, "context_precision": prec, "faithfulness": faith}


async def _generate_grounded_answer(
    client,
    model: str,
    query: str,
    contexts: List[str],
) -> str:
    context_block = "\n\n---\n\n".join(f"[{i+1}] {c[:1500]}" for i, c in enumerate(contexts[:5]))
    resp = await client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Ivan, Nav Thethi's digital twin. Answer the user's question concisely and accurately "
                    "using ONLY the provided retrieved context. If a detail is not in the context, state that you "
                    "do not have verified information on it. Never invent facts, URLs, or numbers."
                ),
            },
            {
                "role": "user",
                "content": f"RETRIEVED CONTEXT:\n{context_block}\n\nQUESTION:\n{query}",
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()


async def run_evaluation(args: argparse.Namespace) -> None:
    # Ensure repo root is importable
    repo_root = str(Path(args.repo_root).resolve())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from dotenv import load_dotenv
    load_dotenv(Path(repo_root) / ".env")

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from app.core.config import settings
    from app.retrieval.embeddings import get_embedding_service
    from app.retrieval.retriever import Retriever
    from app.retrieval.schemas import RetrievalQuery

    # Override hybrid search flag based on CLI mode
    if args.mode == "baseline":
        settings.HYBRID_SEARCH_ENABLED = False
    elif args.mode == "hybrid":
        settings.HYBRID_SEARCH_ENABLED = True

    with open(args.dataset, "r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)
    if args.limit and args.limit > 0:
        dataset = dataset[: args.limit]

    api_key = os.getenv("OPENROUTER_API_KEY") or settings.OPENROUTER_API_KEY.get_secret_value()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing from environment / .env")

    base_url = settings.OPENROUTER_BASE_URL.rstrip("/")
    judge_model = args.judge_model or os.getenv("RAGAS_JUDGE_MODEL", "openai/gpt-4o-mini")
    gen_model = args.gen_model or settings.DEFAULT_LLM_MODEL

    print(f"Mode        : {args.mode} (HYBRID_SEARCH_ENABLED={settings.HYBRID_SEARCH_ENABLED})")
    print(f"Dataset     : {args.dataset} ({len(dataset)} samples)")
    print(f"Top-K       : {args.top_k} (min_score={args.min_score})")
    print(f"Judge Model : {judge_model}")
    print(f"Eval Scope  : {'retrieval-only (Recall + Precision)' if args.retrieval_only else 'end-to-end (Recall + Precision + Faithfulness)'}")

    judge = RagasJudge(api_key=api_key, base_url=base_url, judge_model=judge_model)
    print(f"RAGAS API   : {judge.api_mode}\n")

    engine = create_async_engine(settings.DATABASE_URL, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    embedding_service = get_embedding_service()

    # Step A: Run DB retrieval sequentially (safe for single async session / avoids pool contention)
    retrieved_records: List[Dict[str, Any]] = []
    async with session_factory() as session:
        retriever = Retriever(session, embedding_service)
        for idx, item in enumerate(dataset, start=1):
            kb_filters = None if args.no_kb_filter else (item.get("expected_kb") or None)
            rq = RetrievalQuery(
                query_text=item["query"],
                top_k=args.top_k,
                scope=_build_scope(item.get("scope", "shared")),
                knowledge_base_filters=kb_filters,
                min_score=args.min_score,
                rerank=False,
            )
            t0 = time.perf_counter()
            res = await retriever.retrieve(rq)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            top_contexts = [ev.content for ev in res.evidence[: args.top_k]]
            kw_hit = _keyword_hit_rate(top_contexts, item.get("expected_keywords") or [])
            retrieved_records.append({
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "reference": item["reference"],
                "contexts": top_contexts,
                "retrieved_docs": [ev.document_name for ev in res.evidence[: args.top_k]],
                "retrieval_ms": elapsed_ms,
                "keyword_hit_at_5": kw_hit,
                "vector_candidates": res.retrieval_metadata.get("vector_candidates", 0),
                "lexical_candidates": res.retrieval_metadata.get("lexical_candidates", 0),
            })
            print(
                f"[{idx:02d}/{len(dataset):02d}] {item['id']:<10} | {elapsed_ms:6.1f} ms | "
                f"chunks={len(top_contexts)} (vec={res.retrieval_metadata.get('vector_candidates', 0)}, "
                f"lex={res.retrieval_metadata.get('lexical_candidates', 0)}) | kw_hit={kw_hit:.2f}"
            )

    await engine.dispose()

    # Step B: Score with RAGAS judge concurrently (rate-limited with semaphore)
    sem = asyncio.Semaphore(args.concurrency)
    print(f"\nScoring {len(retrieved_records)} samples with RAGAS ({judge_model}, concurrency={args.concurrency})...")

    async def _eval_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            answer_text: Optional[str] = None
            if not args.retrieval_only:
                try:
                    answer_text = await _generate_grounded_answer(
                        judge.client, gen_model, rec["query"], rec["contexts"]
                    )
                except Exception as exc:
                    print(f"    [warn] Answer generation failed for {rec['id']}: {exc}", file=sys.stderr)
                    answer_text = ""

            scores = await judge.score_sample(
                query=rec["query"],
                reference=rec["reference"],
                retrieved_contexts=rec["contexts"],
                response=answer_text,
            )
            out_row = {
                "id": rec["id"],
                "category": rec["category"],
                "query": rec["query"],
                "reference": rec["reference"],
                "retrieved_docs": rec["retrieved_docs"],
                "retrieval_ms": rec["retrieval_ms"],
                "keyword_hit_at_5": rec["keyword_hit_at_5"],
                "vector_candidates": rec["vector_candidates"],
                "lexical_candidates": rec["lexical_candidates"],
                "context_recall": scores["context_recall"],
                "context_precision": scores["context_precision"],
                "faithfulness": scores["faithfulness"],
            }
            if answer_text is not None:
                out_row["generated_answer"] = answer_text
            print(
                f"  -> {rec['id']:<10} | recall={out_row['context_recall']} | "
                f"precision={out_row['context_precision']} | faith={out_row['faithfulness']}"
            )
            return out_row

    scored_rows = await asyncio.gather(*(_eval_one(r) for r in retrieved_records))

    summary = {
        "context_recall": _safe_mean([r["context_recall"] for r in scored_rows]),
        "context_precision": _safe_mean([r["context_precision"] for r in scored_rows]),
        "faithfulness": _safe_mean([r["faithfulness"] for r in scored_rows]),
        "keyword_hit_at_5": _safe_mean([r["keyword_hit_at_5"] for r in scored_rows]),
        "avg_retrieval_ms": _safe_mean([r["retrieval_ms"] for r in scored_rows]),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "hybrid_search_enabled": settings.HYBRID_SEARCH_ENABLED,
        "rrf_k": settings.HYBRID_RRF_K,
        "vector_weight": settings.HYBRID_VECTOR_WEIGHT,
        "lexical_weight": settings.HYBRID_LEXICAL_WEIGHT,
        "top_k": args.top_k,
        "min_score": args.min_score,
        "judge_model": judge_model,
        "generation_model": None if args.retrieval_only else gen_model,
        "ragas_api": judge.api_mode,
        "total_samples": len(scored_rows),
        "summary": summary,
        "samples": scored_rows,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ EVALUATION SUMMARY ================")
    for k, v in summary.items():
        if v is not None:
            print(f"  {k:<22}: {v}")
    print(f"  Saved report to       : {args.out}")

    # Show bottom 5 queries by Context Recall + Precision for quick debugging
    ranked_worst = sorted(
        scored_rows,
        key=lambda r: _safe_mean([r["context_recall"], r["context_precision"]]) or 0.0,
    )[:5]
    print("\nBottom 5 Queries:")
    for r in ranked_worst:
        print(
            f"  {r['id']:<10} | recall={r['context_recall']} prec={r['context_precision']} "
            f"kw={r['keyword_hit_at_5']} | {r['query'][:60]}"
        )
    print("====================================================\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone RAGAS + Hybrid Search evaluator for IVAN")
    p.add_argument("--mode", choices=["baseline", "hybrid"], default="baseline", help="Retrieval mode to test")
    p.add_argument("--dataset", default="ragas_golden_dataset.json", help="Path to golden dataset JSON")
    p.add_argument("--out", default="baseline_scores.json", help="Output JSON report path")
    p.add_argument("--repo-root", default=".", help="Path to IVAN repository root")
    p.add_argument("--top-k", type=int, default=5, help="Top-K retrieved chunks passed to RAGAS (matches prompt_builder top-5 cap)")
    p.add_argument("--min-score", type=float, default=0.25, help="Minimum vector similarity floor")
    p.add_argument("--no-kb-filter", action="store_true", help="Disable expected_kb filter to stress-test cross-KB search")
    p.add_argument("--retrieval-only", action="store_true", help="Only compute Context Recall & Precision (skip answer generation + Faithfulness)")
    p.add_argument("--judge-model", default=None, help="OpenRouter judge model (default: openai/gpt-4o-mini)")
    p.add_argument("--gen-model", default=None, help="OpenRouter generation model (default: settings.DEFAULT_LLM_MODEL)")
    p.add_argument("--concurrency", type=int, default=3, help="Max concurrent RAGAS judge calls")
    p.add_argument("--limit", type=int, default=0, help="Run only first N samples (0 = all)")
    p.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "HYBRID_JSON"), help="Compare two saved reports")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.compare:
        _compare_reports(args.compare[0], args.compare[1])
        return
    asyncio.run(run_evaluation(args))


if __name__ == "__main__":
    main()
