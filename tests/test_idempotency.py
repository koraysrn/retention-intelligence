"""Durable idempotency store and audit log concurrency tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.agents import actions
from src.agents.idempotency import IdempotencyStore

ROOT = Path(__file__).resolve().parents[1]


def test_store_is_atomic_under_concurrent_workers(tmp_path) -> None:
    store = IdempotencyStore(tmp_path / "idem.sqlite3", ttl_seconds=60)
    barrier = threading.Barrier(16)

    def consume() -> bool:
        barrier.wait()
        return store.consume("same-key")

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: consume(), range(16)))
    assert results.count(True) == 1
    assert results.count(False) == 15


def test_store_persists_across_restart(tmp_path) -> None:
    path = tmp_path / "idem.sqlite3"
    assert IdempotencyStore(path).consume("restart-key") is True
    assert IdempotencyStore(path).consume("restart-key") is False


def test_store_persists_across_processes(tmp_path) -> None:
    path = tmp_path / "idem.sqlite3"
    script = (
        "import sys; from src.agents.idempotency import IdempotencyStore; "
        "print(IdempotencyStore(sys.argv[1]).consume(sys.argv[2]))"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    first = subprocess.run(
        [sys.executable, "-c", script, str(path), "worker-key"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    second = subprocess.run(
        [sys.executable, "-c", script, str(path), "worker-key"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert first.stdout.strip() == "True"
    assert second.stdout.strip() == "False"


def test_store_ttl_allows_retry_after_expiry(tmp_path) -> None:
    store = IdempotencyStore(tmp_path / "idem.sqlite3", ttl_seconds=0)
    assert store.consume("expiring-key") is True
    assert store.consume("expiring-key") is True


def test_store_release_allows_retry(tmp_path) -> None:
    store = IdempotencyStore(tmp_path / "idem.sqlite3", ttl_seconds=60)
    assert store.consume("released-key") is True
    store.release("released-key")
    assert store.consume("released-key") is True


def test_audit_log_appends_are_not_corrupted_by_concurrency(tmp_path, monkeypatch) -> None:
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(actions, "AUDIT_LOG", audit_path)

    def write(index: int) -> None:
        actions._audit({"index": index, "sent": index})

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(write, range(50)))

    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50
    parsed = [json.loads(line) for line in lines]
    assert sorted(record["index"] for record in parsed) == list(range(50))
