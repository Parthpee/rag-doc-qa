#!/usr/bin/env python3
"""Retrieval evaluation for the TF-IDF index.

Runs labelled queries (JSON) against the index and reports hit@1, hit@k and
mean reciprocal rank (MRR), where a "hit" means a retrieved chunk comes from
the expected source file. The bundled queries target the tiny sample docs, so
the numbers only sanity-check the pipeline — they are not a benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_qa import TfidfIndex, load_documents


def evaluate_retrieval(index: TfidfIndex, queries: list[dict], top_k: int = 3) -> dict:
    """queries: [{"question": str, "expected_source": "file.txt"}, ...]"""
    if not queries:
        raise ValueError("no queries provided")
    rows = []
    for q in queries:
        if "question" not in q or "expected_source" not in q:
            raise ValueError("each query needs 'question' and 'expected_source'")
        results = index.search(q["question"], top_k=top_k)
        rank = None
        for i, (chunk, _score) in enumerate(results, start=1):
            if Path(chunk.source).name == q["expected_source"]:
                rank = i
                break
        rows.append({
            "question": q["question"],
            "expected_source": q["expected_source"],
            "rank": rank,
            "retrieved": [Path(c.source).name for c, _ in results],
        })
    n = len(rows)
    return {
        "num_queries": n,
        "top_k": top_k,
        "hit_at_1": sum(1 for r in rows if r["rank"] == 1) / n,
        f"hit_at_{top_k}": sum(1 for r in rows if r["rank"] is not None) / n,
        "mrr": sum(1.0 / r["rank"] for r in rows if r["rank"]) / n,
        "per_query": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate TF-IDF retrieval on labelled queries.")
    parser.add_argument("docs", nargs="+", type=Path, help="Text/markdown files or directories")
    parser.add_argument("--queries", type=Path, default=Path(__file__).parent / "eval_queries.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Emit full results as JSON")
    args = parser.parse_args(argv)
    try:
        queries = json.loads(args.queries.read_text(encoding="utf-8"))
        index = TfidfIndex(load_documents(args.docs))
        result = evaluate_retrieval(index, queries, top_k=args.top_k)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Queries: {result['num_queries']}  (sample docs only — sanity check, not a benchmark)")
        print(f"hit@1: {result['hit_at_1']:.3f}   hit@{args.top_k}: {result[f'hit_at_{args.top_k}']:.3f}   MRR: {result['mrr']:.3f}")
        for row in result["per_query"]:
            mark = f"rank {row['rank']}" if row["rank"] else "MISS"
            print(f"  [{mark}] {row['question']}  (expected {row['expected_source']}, got {row['retrieved']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
