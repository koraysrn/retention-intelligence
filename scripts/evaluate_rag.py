"""Evaluate retrieval quality (Recall@k and MRR) on the committed evaluation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL = ROOT / "configs" / "eval" / "retrieval_eval.jsonl"


def evaluate_retrieval(eval_path: Path = DEFAULT_EVAL, top_k: int = 3) -> dict:
    from src.agents.rag import RAGRetriever

    retriever = RAGRetriever()
    cases = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    recall_hits = 0
    reciprocal_rank_sum = 0.0
    details: list[dict] = []
    for case in cases:
        result = retriever.retrieve(str(case["query"]), top_k=top_k)
        retrieved_ids = [str(item["id"]) for item in result.citations]
        relevant = set(case.get("relevant", []))
        hit = bool(relevant & set(retrieved_ids))
        recall_hits += 1 if hit else 0
        rank = next(
            (index + 1 for index, doc_id in enumerate(retrieved_ids) if doc_id in relevant),
            None,
        )
        reciprocal_rank_sum += 1.0 / rank if rank else 0.0
        details.append(
            {
                "query": case["query"],
                "relevant": sorted(relevant),
                "retrieved": retrieved_ids,
                "hit": hit,
            }
        )
    total = max(1, len(cases))
    return {
        "cases": len(cases),
        "top_k": top_k,
        "recall_at_k": round(recall_hits / total, 4),
        "mrr": round(reciprocal_rank_sum / total, 4),
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-recall", type=float, default=0.8)
    args = parser.parse_args(argv)
    payload = evaluate_retrieval(args.eval, args.top_k)
    rendered = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if payload["recall_at_k"] >= args.min_recall else 1


if __name__ == "__main__":
    raise SystemExit(main())
