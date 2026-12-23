"""Real-record and refusal controls for the connected-GUM requalification."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from ailm._publication_inventory import validate_publication_execution_binding
from ailm._publication_types import DerivativeError
from ailm.connected_requalification import (
    LOSS_TOLERANCE,
    RECORDER,
    REQUALIFICATION_PATH,
    canonical_json,
    measured_uncertainty,
    requalifies,
    validate_requalification,
)
from ailm.corpus.connected_gum import load_frozen_population
from ailm.verification.connected_provenance import canonical_execution_binding

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "output/reports/connected_gum.json"


@pytest.fixture
def retained(tmp_path):
    """The real record beside the few files its validator reads."""
    for name in (
        REQUALIFICATION_PATH,
        RECORDER,
        "data/publication_derivative.json",
        "data/publication_sources.json",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, tmp_path / name)
    record = json.loads((tmp_path / REQUALIFICATION_PATH).read_bytes())
    return tmp_path, record, REPORT.read_bytes(), canonical_execution_binding(ROOT)


def _save(root: Path, record: dict) -> None:
    (root / REQUALIFICATION_PATH).write_bytes(canonical_json(record))


def test_retained_record_covers_the_whole_population_on_the_current_inputs(retained):
    root, record, report, current = retained
    assert (root / REQUALIFICATION_PATH).read_bytes() == canonical_json(record)
    assert requalifies(root, report)
    assert 0 <= validate_requalification(root, report, current) <= LOSS_TOLERANCE
    population, _ = load_frozen_population(ROOT)
    assert tuple(row["document_id"] for row in record["documents"]) == population.document_ids
    assert record["execution_binding"] == current


def test_strict_publication_binding_still_refuses_changed_dependencies(retained):
    _, _, report, current = retained
    recorded = json.loads(report)["execution_binding"]
    assert recorded["uv.lock"] != current["uv.lock"]
    with pytest.raises(DerivativeError, match="incomplete or changed"):
        validate_publication_execution_binding(ROOT, recorded, current)


def test_absent_record_admits_nothing(retained):
    root, _, report, current = retained
    (root / REQUALIFICATION_PATH).unlink()
    assert not requalifies(root, report)
    with pytest.raises((DerivativeError, OSError)):
        validate_requalification(root, report, current)


def test_record_does_not_transfer_to_other_report_bytes(retained):
    root, _, report, current = retained
    assert not requalifies(root, report + b"\n")
    with pytest.raises(DerivativeError, match="different published report"):
        validate_requalification(root, report + b"\n", current)


@pytest.mark.parametrize(
    "name", ["pyproject.toml", "uv.lock", "src/ailm/levels/connected.py", "vendor"]
)
def test_any_later_input_change_needs_a_new_replay(retained, name):
    root, _, report, current = retained
    name = next(key for key in current if key.startswith(name))
    with pytest.raises(DerivativeError, match="not measured on the current inputs"):
        validate_requalification(root, report, current | {name: "f" * 64})


def test_changed_recorder_needs_a_new_replay(retained):
    root, _, report, current = retained
    with (root / RECORDER).open("a", encoding="utf-8") as stream:
        stream.write("# changed\n")
    with pytest.raises(DerivativeError, match="recorder changed"):
        validate_requalification(root, report, current)


def _loss(record: dict, delta: float) -> None:
    record["documents"][0]["integrated"]["letter_log_loss"] += delta
    record["uncertainty"] = measured_uncertainty(record["documents"])


@pytest.mark.parametrize(
    "defect,expected",
    [
        ("loss", "beyond the loss tolerance"),
        ("count", "replay changed documents"),
        ("subset", "length of documents"),
        ("order", r"documents\[0\]"),
        ("bootstrap", "bootstrap does not reproduce"),
        ("outcome", "bootstrap does not reproduce"),
        ("digest", "execution digest differs"),
        ("inventory", "not measured on the current inputs"),
        ("extra_field", "missing/unknown fields"),
        ("schema", "unsupported requalification schema"),
    ],
)
def test_inconsistent_or_partial_replay_is_refused(retained, defect, expected):
    root, record, report, current = retained
    match defect:
        case "loss":
            _loss(record, 10 * LOSS_TOLERANCE)
        case "count":
            record["documents"][0]["integrated"]["oov_tokens"] += 1
        case "subset":
            record["documents"].pop()
            record["uncertainty"] = measured_uncertainty(record["documents"])
        case "order":
            record["documents"].reverse()
            record["uncertainty"] = measured_uncertainty(record["documents"])
        case "bootstrap":
            record["uncertainty"]["ci_low"] += 1e-9
        case "outcome":
            record["uncertainty"]["outcome"] = "unresolved"
        case "digest":
            record["execution_sha256"] = "0" * 64
        case "inventory":
            del record["execution_binding"]["uv.lock"]
            record["execution_sha256"] = hashlib.sha256(
                canonical_json(record["execution_binding"])
            ).hexdigest()
        case "extra_field":
            record["note"] = "accepted"
        case "schema":
            record["schema"] = "ailm-connected-gum-report-v1"
    _save(root, record)
    with pytest.raises(DerivativeError, match=expected):
        validate_requalification(root, report, current)


@pytest.mark.parametrize("jobs", [1, 3, 4, 50])
def test_replay_partition_keeps_every_document_once(monkeypatch, jobs):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    sys.modules.pop("requalify_connected_gum", None)
    from requalify_connected_gum import partition

    _, documents = load_frozen_population(ROOT)
    groups = partition(documents, jobs)
    assert all(len(group) >= 2 for group in groups)
    names = [document.document_id for group in groups for document in group]
    assert sorted(names) == sorted(document.document_id for document in documents)
    assert len(names) == len(set(names))
