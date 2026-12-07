#!/usr/bin/env python3
"""Verify the filter ranking files against the LLM's final selection and compare.

Reads results/bm25_kept.json and results/laya_kept.json, joins each on the
dataset by row id, and for every query derives k from the ground truth (the
number of finally-selected tools in `answers`). The filter must fill exactly
k slots from its ranking; success = exact set match.

Usage:
    python scripts/compare.py
    python scripts/compare.py --bm25 results/bm25_kept.json --laya results/laya_kept.json
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toolselect import config  # noqa: E402
from toolselect.data import load_examples  # noqa: E402


def load_picks(path: Path) -> dict | None:
    if not path.exists():
        print(f"  (not found: {path} — run the filter first)")
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"  loaded {payload['filter']}: {payload['n_queries']} queries, "
          f"seed={payload['seed']}")
    return payload


def ranking_of(rec: dict) -> list[str]:
    """Full ranked tool list for one record.

    Prefers an explicit "ranking"; derives it from raw "scores" (older laya
    files). Requires one of the two.
    """
    if "ranking" in rec:
        return rec["ranking"]
    if "scores" in rec:
        return [s["tool"] for s in sorted(
            rec["scores"], key=lambda s: (-s.get("p_true", 0), -s.get("relevance", 0)))]
    raise KeyError(f"record id={rec.get('id')} has neither 'ranking' nor 'scores' — "
                   "re-run the filter to produce the new format")


def oracle_score(picks_payload: dict, by_id: dict) -> dict:
    """Dynamic-k evaluation: for each query, k = number of finally-selected
    tools; the filter must fill exactly k slots; success = exact set match.

    Diagnostic for comparing filters. A deployed filter does not know the
    true k — that knowledge is part of the problem it must solve.
    """
    n = exact = 0
    jaccard_sum = 0.0
    top1_hits = 0
    failures = []
    for rec in picks_payload["picks"]:
        ex = by_id.get(str(rec["id"]))
        if ex is None or not ex.used:
            continue
        ranking = ranking_of(rec)
        k = len(ex.used)
        topk = set(ranking[:k])
        exact += 1 if topk == ex.used else 0
        union = topk | ex.used
        jaccard_sum += len(topk & ex.used) / len(union) if union else 1.0
        if ranking and ranking[0] in ex.used:
            top1_hits += 1
        if topk != ex.used and len(failures) < 5:
            failures.append((ex.id, sorted(topk - ex.used), sorted(ex.used - topk)))
        n += 1
    return {
        "filter": picks_payload["filter"],
        "n": n,
        "exact_match": exact / max(1, n),
        "avg_jaccard": jaccard_sum / max(1, n),
        "top1_hit": top1_hits / max(1, n),
        "failures": failures,
    }


def overlap(picks_a: dict, picks_b: dict) -> dict:
    """How much do the two filters agree?"""
    rank_a = {str(r["id"]): ranking_of(r) for r in picks_a["picks"]}
    rank_b = {str(r["id"]): ranking_of(r) for r in picks_b["picks"]}
    common_ids = rank_a.keys() & rank_b.keys()
    if not common_ids:
        return {"identical": 0.0, "top1_same": 0.0}
    identical = sum(1 for i in common_ids if rank_a[i] == rank_b[i])
    top1_same = sum(1 for i in common_ids
                    if rank_a[i] and rank_b[i] and rank_a[i][0] == rank_b[i][0])
    return {"identical": identical / len(common_ids),
            "top1_same": top1_same / len(common_ids)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25", type=Path,
                        default=config.RESULTS_DIR / "bm25_kept.json")
    parser.add_argument("--laya", type=Path,
                        default=config.RESULTS_DIR / "laya_kept.json")
    parser.add_argument("--clef", type=Path,
                        default=config.RESULTS_DIR / "clef_kept.json")
    args = parser.parse_args()

    print("Loading dataset (ground truth) ...")
    # Hardcoded: only rows with config.MIN_POOL candidate tools are evaluated,
    # everywhere (filters and comparison). Anything else in old result files
    # is silently skipped here.
    by_id = {ex.id: ex for ex in load_examples()
             if len(ex.tools) == config.MIN_POOL}
    print(f"  {len(by_id):,} rows with exactly {config.MIN_POOL} candidate tools")

    print("Loading ranking files ...")
    bm25_payload = load_picks(args.bm25)
    laya_payload = load_picks(args.laya)
    clef_payload = load_picks(args.clef)
    payloads = [p for p in (bm25_payload, laya_payload, clef_payload) if p]
    if not payloads:
        print("nothing to compare — run scripts/run_bm25.py first")
        return 1

    print("\n=== dynamic-k exact match ===")
    print("  k = number of finally-selected tools (from the ground truth);")
    print("  the filter must fill exactly k slots; success = exact set match.")
    print("  Diagnostic for comparing filters — a deployed filter does not")
    print("  know the true k.")
    for payload in payloads:
        rep = oracle_score(payload, by_id)
        print(f"\n[{rep['filter']}]  ({rep['n']} queries)")
        print(f"  exact set match      : {rep['exact_match']:6.1%}")
        print(f"  avg set overlap      : {rep['avg_jaccard']:6.1%}  (Jaccard)")
        print(f"  rank-1 is needed     : {rep['top1_hit']:6.1%}")
        if rep["failures"]:
            print("  first failures:")
            for ex_id, extra, missing in rep["failures"]:
                print(f"    id={ex_id}  wrongly_kept={extra}  missed={missing}")

    if len(payloads) == 2:
        ov = overlap(bm25_payload, laya_payload)
        print("\n=== head-to-head ===")
        print(f"  identical rankings   : {ov['identical']:6.1%}")
        print(f"  same rank-1 tool     : {ov['top1_same']:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
