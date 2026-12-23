# /// script
# requires-python = ">=3.11"
# ///
# Run: .venv/bin/python scripts/requalify_connected_gum.py --jobs 4
"""Replay the published connected-GUM comparison on changed inputs, as a separate record.

Run this when a dependency or another bound input changes. It scores the complete
frozen population with the live runtime, compares every count and loss with the
published report, and writes ``data/connected_gum/requalification.json`` only when
they agree. It never writes the published report or the claims ledger, and it has
no subset, precomputed-score or tolerance option. A replay that disagrees is a new
result: it exits nonzero, writes nothing, and needs its own decision.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from _artifact_io import atomic_write_bytes  # noqa: E402

from ailm._publication_inventory import file_hash  # noqa: E402
from ailm.connected_requalification import (  # noqa: E402
    RECORDER,
    REQUALIFICATION_PATH,
    REQUALIFICATION_SCHEMA,
    canonical_json,
    measured_uncertainty,
    require_agreement,
    validate_requalification,
)
from ailm.corpus.connected_gum import (  # noqa: E402
    GumDocument,
    GumProtocolError,
    load_frozen_population,
)
from ailm.levels.connected_builder import load_connected_model  # noqa: E402
from ailm.levels.connected_evaluation import evaluate_documents  # noqa: E402
from ailm.verification.connected_provenance import canonical_execution_binding  # noqa: E402

NUMERICAL_PACKAGES = ("inferactively-pymdp", "jax", "jaxlib", "numpy", "scipy", "equinox")
SCOPE = (
    "software requalification on the already scored population; not a new sample, "
    "not independent replication and not a replacement for the published report"
)


def locked_versions(root: Path) -> dict[str, str]:
    """Return the installed numerical versions, refusing any that differ from the lock."""
    locked = {
        package["name"]: package["version"]
        for package in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]
    }
    installed = {name: importlib.metadata.version(name) for name in NUMERICAL_PACKAGES}
    changed = {name: value for name, value in installed.items() if locked.get(name) != value}
    if changed:
        raise GumProtocolError(f"installed packages differ from uv.lock: {changed}")
    return {"python": platform.python_version(), **installed}


def partition(documents: Sequence[GumDocument], jobs: int) -> tuple[tuple[GumDocument, ...], ...]:
    """Split whole documents into balanced groups; the scorer requires at least two each."""
    groups = min(max(jobs, 1), len(documents) // 2)
    ordered = sorted(documents, key=lambda document: (-len(document.text), document.document_id))
    return tuple(tuple(ordered[index::groups]) for index in range(groups))


def score(documents: tuple[GumDocument, ...]) -> list[dict]:
    """Score one group in this process with the live runtime."""
    rows = []
    for pair in evaluate_documents(load_connected_model(), documents):
        rows.append(json.loads(canonical_json(dataclasses.asdict(pair))))
        print(f"scored {pair.document_id} gain {pair.letter_gain!r}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=1, help="processes, each scoring whole documents"
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    population, documents = load_frozen_population(PROJECT_ROOT)
    report_bytes = (PROJECT_ROOT / "output/reports/connected_gum.json").read_bytes()
    report = json.loads(report_bytes)
    versions = locked_versions(PROJECT_ROOT)
    recorder = file_hash(PROJECT_ROOT / RECORDER)
    before = canonical_execution_binding(PROJECT_ROOT)

    if args.jobs > 1:
        # One core per process: whole documents run in parallel instead of matrix operations.
        os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(name, "1")
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        scored = [
            row for rows in pool.map(score, partition(documents, args.jobs), 1) for row in rows
        ]
    by_document = {row["document_id"]: row for row in scored}
    if len(scored) != len(by_document) or set(by_document) != set(population.document_ids):
        raise GumProtocolError("replay did not score the complete frozen population once")
    if (
        canonical_execution_binding(PROJECT_ROOT) != before
        or file_hash(PROJECT_ROOT / RECORDER) != recorder
        or (PROJECT_ROOT / "output/reports/connected_gum.json").read_bytes() != report_bytes
    ):
        raise GumProtocolError("inputs changed during the replay")

    rows = [by_document[identifier] for identifier in population.document_ids]
    uncertainty = measured_uncertainty(rows)
    largest = max(
        require_agreement(report["documents"], rows, "documents"),
        require_agreement(report["uncertainty"], uncertainty, "uncertainty"),
    )
    record = {
        "schema": REQUALIFICATION_SCHEMA,
        "scope": SCOPE,
        "published_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "recorder_sha256": recorder,
        "execution_binding": before,
        "execution_sha256": hashlib.sha256(canonical_json(before)).hexdigest(),
        "versions": versions,
        "platform": f"{platform.system()} {platform.machine()}",
        "uncertainty": uncertainty,
        "documents": rows,
    }
    atomic_write_bytes(PROJECT_ROOT / REQUALIFICATION_PATH, canonical_json(record))
    validate_requalification(PROJECT_ROOT, report_bytes, before)
    print(f"requalified {len(rows)} documents; largest loss difference {largest!r} nats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
