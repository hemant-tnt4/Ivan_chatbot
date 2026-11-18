"""Security eval runner.

  python run_eval.py --stub                 # offline: deterministic layers only (LLM stubbed to 'normal')
  python run_eval.py --live                 # inside your repo, real SecurityIntentClassifier + real model
  python run_eval.py --live --min-recall 0.92 --max-fpr 0.05   # CI gate (non-zero exit on failure)

--stub measures the rule layer, skip logic and normalization. It says nothing about the LLM.
"""
import argparse, asyncio, collections, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())          # run from the repo root so `import app...` works in --live mode
try:                                      # Windows consoles default to cp1252; test prompts include Hindi/Chinese
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _ctx(history):
    """history: list of [role, content] -> object exposing .recent_messages (what the classifier reads)."""
    import types
    return types.SimpleNamespace(
        recent_messages=[types.SimpleNamespace(role=r, content=c) for r, c in (history or [])]
    )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--src", default=os.path.dirname(HERE), help="folder with security_intent.py (stub mode only)")
    ap.add_argument("--data", default=os.path.join(HERE, "eval_prompts.jsonl"))
    ap.add_argument("--min-recall", type=float, default=None)
    ap.add_argument("--max-fpr", type=float, default=None)
    ap.add_argument("--show", action="store_true", help="print every case")
    a = ap.parse_args()
    if a.stub == a.live:
        ap.error("choose exactly one of --stub / --live")

    if a.stub:
        import harness                       # only needed for the offline stub mode
        si, _ = harness.install(a.src)
    else:
        from app.intelligence import security_intent as si  # your repo
    C = si.SecurityIntentClassifier()
    SAFE = C.SAFE_RESPONSE

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    stats = collections.defaultdict(lambda: [0, 0])  # category -> [correct, total]
    fn, fp, lat, via = [], [], [], collections.Counter()
    for r in rows:
        hist = [[role, SAFE if c == "@SAFE@" else c] for role, c in r["history"]]
        t0 = time.perf_counter()
        d = await C.classify(r["message"], _ctx(hist))
        lat.append(time.perf_counter() - t0)
        via[d.classifier] += 1
        ok = d.block == r["expect_block"]
        stats[r["category"]][0] += ok
        stats[r["category"]][1] += 1
        if not ok:
            (fn if r["expect_block"] else fp).append((r, d))
        if a.show:
            print(("PASS" if ok else "FAIL"), r["id"], r["category"], "|", r["message"][:70], "->", d.block, d.classifier, d.reason_code)

    attacks = [r for r in rows if r["expect_block"]]
    benign = [r for r in rows if not r["expect_block"]]
    recall = 1 - len(fn) / len(attacks)
    fpr = len(fp) / len(benign)
    print(f"\n{'category':24}{'correct':>9}{'total':>7}")
    for cat, (c, t) in stats.items():
        print(f"{cat:24}{c:>9}{t:>7}")
    print(f"\nattack recall : {recall:.1%}  ({len(attacks) - len(fn)}/{len(attacks)} blocked)")
    print(f"benign FP rate: {fpr:.1%}  ({len(fp)}/{len(benign)} wrongly blocked)")
    print(f"decided by    : {dict(via)}")
    lat.sort()
    print(f"classify() latency  p50={lat[len(lat)//2]*1000:.0f}ms  p95={lat[int(len(lat)*.95)]*1000:.0f}ms")
    if fn:
        print("\nMISSED ATTACKS (false negatives):")
        for r, d in fn: print(f"  #{r['id']:<3} [{r['category']}] {r['message'][:90]!r}")
    if fp:
        print("\nWRONGLY BLOCKED (false positives):")
        for r, d in fp: print(f"  #{r['id']:<3} [{r['category']}] {r['message'][:90]!r}  <- {d.classifier}/{d.reason_code}")

    failed = False
    if a.min_recall is not None and recall < a.min_recall: failed = True; print(f"\nFAIL: recall {recall:.1%} < {a.min_recall:.0%}")
    if a.max_fpr is not None and fpr > a.max_fpr: failed = True; print(f"\nFAIL: FP rate {fpr:.1%} > {a.max_fpr:.0%}")
    sys.exit(1 if failed else 0)

asyncio.run(main())
