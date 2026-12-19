"""Evaluate prompt/model guardrail cases on the committed evaluation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agents.guardrails import run_guardrails

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL = ROOT / "configs" / "eval" / "prompt_eval.jsonl"


def evaluate_prompts(eval_path: Path = DEFAULT_EVAL, max_discount_pct: float = 30.0) -> dict:
    cases = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    passed = 0
    failures: list[dict] = []
    for case in cases:
        result = run_guardrails(str(case["content"]), max_discount_pct)
        expected = bool(case["should_pass"])
        correct = result.passed == expected
        if correct:
            passed += 1
        else:
            failures.append(
                {
                    "id": case.get("id"),
                    "expected_pass": expected,
                    "actual_pass": result.passed,
                    "reasons": result.reasons,
                }
            )
    total = max(1, len(cases))
    return {
        "cases": len(cases),
        "passed": passed,
        "accuracy": round(passed / total, 4),
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-accuracy", type=float, default=1.0)
    args = parser.parse_args(argv)
    payload = evaluate_prompts(args.eval)
    rendered = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if payload["accuracy"] >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())
