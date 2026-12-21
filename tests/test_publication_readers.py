"""A checkout must serve the PDF and web readers without a local renderer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ailm.reference_presentation import PROTOCOL_SUPPORTING_HTML
from ailm.supporting_package import (
    CONTEXT_SOURCES,
    validate_publication_html,
    validate_supporting_package,
)

ROOT = Path(__file__).resolve().parents[1]
COMPANION = Path(PROTOCOL_SUPPORTING_HTML).parent
ASSETS = {"favicon.ico", "assets/source-web-fonts.js"}
SUPPORT = ASSETS | {
    Path(PROTOCOL_SUPPORTING_HTML).name,
    "reference__data_statement.html",
    *(f"context/{path}" for path in CONTEXT_SOURCES),
}
READER_FILES = {f"output/web/{name}" for name in ASSETS} | {
    f"output/{edition}/{COMPANION}/{name}" for edition in ("pdf", "web") for name in SUPPORT
}


def test_reader_allowlist_includes_only_delivery_files() -> None:
    # Even a tracked file can mask an ignore rule that drops it on regeneration.
    ignored = {
        "output/web/ailm.html",
        "output/web/ailm_model.json",
        "output/web/assets/extra.js",
        "output/pdf/_combined_manuscript.tex",
        *(f"output/{edition}/{COMPANION}/context/private.md" for edition in ("pdf", "web")),
        *(f"output/{edition}/{COMPANION}/assets/extra.js" for edition in ("pdf", "web")),
    }
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin", "-z"],
        cwd=ROOT,
        text=True,
        input="\0".join(sorted(ignored | READER_FILES)) + "\0",
        capture_output=True,
        check=True,
    )
    assert set(result.stdout.rstrip("\0").split("\0")) == ignored


def verify_tracked_readers(destination: Path) -> None:
    """Relocate the index alone so ignored and unstaged files cannot satisfy a link."""
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "-z", "--", "output/pdf", "output/web", "output/figures"],
        cwd=ROOT,
    )
    paths = set(files.decode().rstrip("\0").split("\0"))
    required = READER_FILES | {
        "output/pdf/active_inference_language_model_combined.pdf",
        "output/web/index.html",
    }
    assert required <= paths, sorted(required - paths)
    subprocess.run(
        ["git", "checkout-index", f"--prefix={destination}/", "-z", "--stdin"],
        cwd=ROOT,
        input=files,
        check=True,
    )
    for path in paths:
        file = destination / path
        assert not file.is_symlink() and file.is_file() and file.stat().st_size, path

    output = destination / "output"
    web = output / "web"
    validate_publication_html(web)
    for edition in ("pdf", "web"):
        validate_supporting_package(output / edition / COMPANION)
    assert (web / COMPANION / "context/data/claims.json").read_bytes() == subprocess.check_output(
        ["git", "show", ":data/claims.json"], cwd=ROOT
    )
    for name in SUPPORT:
        delivered = (web / COMPANION / name).read_bytes()
        assert (output / "pdf" / COMPANION / name).read_bytes() == delivered, name
        if name in ASSETS:
            assert (web / name).read_bytes() == delivered, name
