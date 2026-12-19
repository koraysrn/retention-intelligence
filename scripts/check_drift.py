"""Drift check CLI entrypoint for scheduled monitoring and retraining."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from src.config import settings
from src.monitoring.retrain import check_and_retrain, rollback_to_previous


def _read_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input data not found: {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Run drift detection and optional retraining")
    parser.add_argument("--reference", type=Path, help="Reference feature parquet/csv")
    parser.add_argument("--current", type=Path, help="Current feature parquet/csv")
    parser.add_argument("--threshold", type=float, default=settings.psi_threshold)
    parser.add_argument("--dry-run", action="store_true", help="Detect drift without retraining")
    parser.add_argument("--timeout-seconds", type=float, default=settings.retrain_timeout_seconds)
    parser.add_argument("--out", type=Path, help="Optional JSON report output path")
    parser.add_argument(
        "--rollback-previous",
        action="store_true",
        help="Roll the promoted model back to the previous version and exit",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=settings.artifacts_dir / "model_ecommerce_ensemble",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.rollback_previous:
        version = rollback_to_previous(args.model_dir)
        payload = {"rolled_back_to": version}
    else:
        if args.reference is None or args.current is None:
            parser.error(
                "--reference and --current are required unless --rollback-previous is used"
            )
        payload = check_and_retrain(
            _read_frame(args.reference),
            _read_frame(args.current),
            threshold=args.threshold,
            dry_run=args.dry_run,
            timeout_seconds=args.timeout_seconds,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))
    return payload


if __name__ == "__main__":
    main()
