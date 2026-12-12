"""Pytest fixtures for rendering the report retained at 270e8af3 without Git history."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from ailm._publication_inventory import validate_publication_execution_binding
from ailm.verification.connected_provenance import canonical_execution_binding

ROOT = Path(__file__).resolve().parents[1]
REPORT = "output/reports/connected_gum.json"
ARCHIVE = ROOT / "tests/fixtures/connected-render-source.tar.xz"
ARCHIVE_SHA256 = "b3a0caf82d9d122d1c9b1e56fc19513ceb47f7b3a55eda010fc755eccdb7fa6d"
RETAINED_SHA256 = {
    REPORT: "ce31e58b324d5b5af1b1f6edc02ecd800bff42f22515e2779ac5a58ceaf9dacb",
    "data/claims.json": "fa6702ff6f9dce1f0d43260fda42369975001a29ab47f9c3d309b45c67d02732",
    "data/publication_sources.json": "e96d0ae70c7c4af0f5037a3144a2018313fcd4fe76cad90e3537196762d26129",
}


def _checked_bytes(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == expected, f"historical fixture digest: {path}"
    return content


@pytest.fixture(scope="session")
def historical_connected_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("historical-connected-render")

    def stage(name: str, content: bytes) -> None:
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)

    report = json.loads(_checked_bytes(ROOT / REPORT, RETAINED_SHA256[REPORT]))
    recorded = report["execution_binding"]
    shared = {
        name: digest for name, digest in recorded.items() if name.startswith(("data/", "vendor/"))
    }
    for name, digest in {
        **shared,
        **RETAINED_SHA256,
        "data/connected_gum/input_manifest.json": report["input_manifest_sha256"],
        "data/connected_gum/protocol.json": report["protocol_sha256"],
        "vendor/en_gum-ud-test.conllu": report["corpus_sha256"],
    }.items():
        stage(name, _checked_bytes(ROOT / name, digest))

    # Reuse only authenticated data. Every mutable source input comes from the old tree.
    expected = set(recorded) - set(shared) | {"data/publication_derivative.json"}
    with tarfile.open(
        fileobj=io.BytesIO(_checked_bytes(ARCHIVE, ARCHIVE_SHA256)), mode="r:xz"
    ) as archive:
        files = [entry for entry in archive if not entry.isdir()]
        assert sorted(entry.name for entry in files) == sorted(expected)
        for entry in files:
            assert entry.isfile()
            stream = archive.extractfile(entry)
            assert stream is not None
            stage(entry.name, stream.read())

    # The report records the measurement package. The historical checkout changes only its URLs.
    validate_publication_execution_binding(root, recorded, canonical_execution_binding(root))
    return root


@pytest.fixture
def historical_connected_renderer(
    historical_connected_root: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    monkeypatch.setenv("AILM_PROJECT_ROOT", str(historical_connected_root))
    return historical_connected_root
