"""KVKK/GDPR data subject access and erasure request helper (prototype)."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from src.agents.pii import mask_pii_obj
from src.config import settings


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype={"customer_id": str})
    return pd.DataFrame()


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False)
    tmp.replace(path)


def _record_audit(artifacts_dir: Path, record: dict) -> None:
    path = artifacts_dir / "dsar_audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(mask_pii_obj(record), ensure_ascii=False) + "\n")


def access_request(customer_id: str, paths: dict[str, Path]) -> dict:
    """Return all customer-level data held in the prototype data stores."""
    result: dict = {"customer_id": str(customer_id), "records": {}}
    for name, path in paths.items():
        frame = _load_frame(path)
        if frame.empty or "customer_id" not in frame.columns:
            continue
        matches = frame[frame["customer_id"].astype(str) == str(customer_id)]
        if not matches.empty:
            result["records"][name] = matches.to_dict(orient="records")
    audit_path = paths.get("audit_log")
    if audit_path and audit_path.exists():
        records = []
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(customer_id) in [str(item) for item in payload.get("customer_ids", [])]:
                records.append(payload)
        if records:
            result["records"]["audit_log"] = records
    return result


def erase_request(
    customer_id: str,
    paths: dict[str, Path],
    artifacts_dir: Path,
    apply: bool = False,
) -> dict:
    """Remove customer rows from profile/score/model stores (idempotent)."""
    counts: dict[str, int] = {}
    frames: dict[str, pd.DataFrame] = {}
    for name in ("profiles", "scores", "model_outputs"):
        path = paths.get(name)
        if path is None:
            continue
        frame = _load_frame(path)
        if frame.empty or "customer_id" not in frame.columns:
            continue
        mask = frame["customer_id"].astype(str) == str(customer_id)
        counts[name] = int(mask.sum())
        if apply and counts[name]:
            frames[name] = frame.loc[~mask]
    if apply:
        for name, frame in frames.items():
            path = paths[name]
            if path is not None:
                _write_frame(frame, path)
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "request_type": "erasure",
        "customer_id": str(customer_id),
        "applied": bool(apply),
        "counts": counts,
    }
    _record_audit(artifacts_dir, record)
    return record


def default_paths() -> dict[str, Path]:
    return {
        "profiles": settings.ecommerce_data,
        "scores": settings.data_processed / "scores.parquet",
        "model_outputs": settings.data_processed / "customer_models.parquet",
        "audit_log": settings.artifacts_dir / "action_audit.jsonl",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer-id", required=True)
    parser.add_argument("--access", action="store_true")
    parser.add_argument("--erase", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = default_paths()
    if args.erase:
        payload = erase_request(args.customer_id, paths, settings.artifacts_dir, apply=args.apply)
    else:
        payload = access_request(args.customer_id, paths)
    rendered = json.dumps(payload, indent=2, default=str)
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
