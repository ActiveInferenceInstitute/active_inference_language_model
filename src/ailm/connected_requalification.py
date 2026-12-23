"""Admit the published connected-GUM report under a changed execution inventory.

The published report stays bound to the inputs that produced it. When a bound
input changes, such as a dependency pin, the strict publication binding refuses
the report. The only other route is the separate record read here: a complete
replay of the same frozen population on exactly the current inputs, whose every
count matches the published report and whose every loss agrees within
``LOSS_TOLERANCE``. The record never replaces the published report or its claims.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Final

from ailm._publication_inventory import (
    file_hash,
    publication_source_bytes,
    read_json,
    read_json_bytes,
)
from ailm._publication_types import (
    DerivativeError,
    JSONMap,
    JSONValue,
    exact_keys,
    hash_string,
    json_map,
    json_text,
    require,
)
from ailm.levels.connected_evaluation import document_uncertainty

REQUALIFICATION_SCHEMA: Final = "ailm-connected-gum-requalification-v1"
REQUALIFICATION_PATH: Final = "data/connected_gum/requalification.json"
RECORDER: Final = "scripts/requalify_connected_gum.py"

#: Largest admitted absolute difference in any loss, in nats. It admits floating-point
#: differences between platforms and library builds, five orders of magnitude below the
#: published interval's width, and no change the published precision could show.
LOSS_TOLERANCE: Final = 1e-7

_FIELDS: Final = frozenset(
    {
        "schema",
        "scope",
        "published_report_sha256",
        "recorder_sha256",
        "execution_binding",
        "execution_sha256",
        "versions",
        "platform",
        "uncertainty",
        "documents",
    }
)


def canonical_json(payload: object) -> bytes:
    """Serialize exactly as the connected report's own recorder does."""
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def require_agreement(published: JSONValue, replayed: JSONValue, where: str) -> float:
    """Return the largest loss difference, refusing any other difference at all."""
    require(type(published) is type(replayed), f"replay changed the type of {where}")
    if isinstance(published, dict) and isinstance(replayed, dict):
        require(published.keys() == replayed.keys(), f"replay changed the fields of {where}")
        pairs = [(published[key], replayed[key], f"{where}.{key}") for key in published]
    elif isinstance(published, list) and isinstance(replayed, list):
        require(len(published) == len(replayed), f"replay changed the length of {where}")
        pairs = [
            (old, new, f"{where}[{index}]")
            for index, (old, new) in enumerate(zip(published, replayed, strict=True))
        ]
    elif isinstance(published, float) and isinstance(replayed, float):
        difference = abs(published - replayed)
        require(
            math.isfinite(difference) and difference <= LOSS_TOLERANCE,
            f"replay moved {where} beyond the loss tolerance",
        )
        return difference
    else:
        require(published == replayed, f"replay changed {where}")
        return 0.0
    return max((require_agreement(*pair) for pair in pairs), default=0.0)


def measured_uncertainty(documents: JSONValue) -> JSONMap:
    """Recompute the registered bootstrap from the replay's own document losses."""
    require(isinstance(documents, list), "replay documents are not a list")
    assert isinstance(documents, list)
    gains = []
    for value in documents:
        row = json_map(value)
        losses = [json_map(row.get(arm)).get("letter_log_loss") for arm in _ARMS]
        require(all(type(loss) is float for loss in losses), "replay loss is not a float")
        disconnected, integrated = (loss for loss in losses if isinstance(loss, float))
        gains.append(disconnected - integrated)
    return json_map(json.loads(canonical_json(dataclasses.asdict(document_uncertainty(gains)))))


_ARMS: Final = ("disconnected", "integrated")


def requalifies(root: Path, report_bytes: bytes) -> bool:
    """Whether a retained record names these exact published report bytes."""
    path = root / REQUALIFICATION_PATH
    if not path.exists() and not path.is_symlink():
        return False
    record = read_json(path)
    return record.get("published_report_sha256") == hashlib.sha256(report_bytes).hexdigest()


def validate_requalification(root: Path, report_bytes: bytes, current: dict[str, str]) -> float:
    """Authenticate the replay record; return its largest loss difference in nats.

    Unlike the publication bridge, no entry is exempt: any later change to a bound
    input, package metadata included, refuses the record until a new full replay.
    """
    record = exact_keys(read_json(root / REQUALIFICATION_PATH), set(_FIELDS), "requalification")
    require(record["schema"] == REQUALIFICATION_SCHEMA, "unsupported requalification schema")
    require(
        hash_string(record["published_report_sha256"]) == hashlib.sha256(report_bytes).hexdigest(),
        "requalification names a different published report",
    )
    require(
        hash_string(record["recorder_sha256"]) == file_hash(root / RECORDER),
        "requalification recorder changed since the replay",
    )
    binding = {
        name: hash_string(value) for name, value in json_map(record["execution_binding"]).items()
    }
    require(
        hash_string(record["execution_sha256"])
        == hashlib.sha256(canonical_json(binding)).hexdigest(),
        "requalification execution digest differs",
    )
    require(binding == current, "requalification was not measured on the current inputs")
    report = read_json_bytes(report_bytes)
    published = json_map(report.get("execution_binding"))
    require(published.keys() == binding.keys(), "requalification input inventory differs")
    declaration = read_json(root / "data/publication_derivative.json")
    commit = hash_string(declaration.get("measurement_commit"), 40)
    require(
        published["pyproject.toml"]
        == hashlib.sha256(publication_source_bytes(root, commit, "pyproject.toml")).hexdigest(),
        "recorded package hash differs from original measurement source",
    )
    for name, value in json_map(record["versions"]).items():
        require(bool(json_text(value)), f"requalification version missing: {name}")
    require(
        measured_uncertainty(record["documents"]) == record["uncertainty"],
        "requalification bootstrap does not reproduce",
    )
    return max(
        require_agreement(report.get(field), record[field], field)
        for field in ("documents", "uncertainty")
    )


__all__ = [
    "LOSS_TOLERANCE",
    "RECORDER",
    "REQUALIFICATION_PATH",
    "REQUALIFICATION_SCHEMA",
    "DerivativeError",
    "canonical_json",
    "measured_uncertainty",
    "requalifies",
    "require_agreement",
    "validate_requalification",
]
