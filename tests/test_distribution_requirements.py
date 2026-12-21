"""Keep the release builder, locked CPU install and distribution declarations in sync."""

from __future__ import annotations

import re
import tomllib
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from scripts.check_python_portability import PROFILES

ROOT = Path(__file__).resolve().parents[1]
# These are reviewed installation minima. A lock satisfying them says nothing
# about an unconstrained installation of a separately distributed wheel.
MINIMUM = {
    "nltk": "3.10.4",
    "pillow": "13.0.0",
    "certifi": "2026.10.23",
    "urllib3": "2.8.0",
    "setuptools": "84.2.1",
}


def _read(name):
    return tomllib.loads((ROOT / name).read_text(encoding="utf-8"))


def _one(packages, name):
    matches = [item for item in packages if item["name"] == name]
    assert len(matches) == 1, f"expected a single {name} record, found {len(matches)}"
    return matches[0]


def _check_builder(config, packages, release):
    # uv resolves the PEP 517 backend separately. A successful non-isolated
    # build alone cannot catch conflicting release-only constraints.
    backend = f"hatchling=={_one(packages, 'hatchling')['version']}"
    assert config["build-system"]["requires"] == [backend]
    assert config["tool"]["uv"]["build-constraint-dependencies"] == [backend]
    assert release["build-constraint-dependencies"] == [backend], "release backend mismatch"
    for group in (config["dependency-groups"], config["project"]["optional-dependencies"]):
        assert [r for r in group["dev"] if Requirement(r).name == "hatchling"] == [backend]


def test_release_backend_matches_locked_and_isolated_builds():
    config = _read("pyproject.toml")
    packages = _read("uv.lock")["package"]
    release = _read("release-uv.toml")
    _check_builder(config, packages, release)
    release["build-constraint-dependencies"] = ["hatchling==0"]
    with pytest.raises(AssertionError, match="release backend mismatch"):
        _check_builder(config, packages, release)


def _check_minimum_versions(versions):
    for name, minimum in MINIMUM.items():
        assert name in versions and versions[name] >= Version(minimum), name


def _check_cpu_paths(packages):
    for parent, children in (
        ("ailm", ("nltk", "requests", "matplotlib", "inferactively-pymdp")),
        ("requests", ("certifi", "urllib3")),
        ("matplotlib", ("pillow",)),
        ("inferactively-pymdp", ("mctx",)),
        ("mctx", ("chex",)),
        ("chex", ("setuptools",)),
    ):
        dependencies = _one(packages, parent)["dependencies"]
        for child in children:
            edge = _one(dependencies, child)
            expected = "python_full_version >= '3.12'" if child == "setuptools" else None
            assert edge.get("marker") == expected, f"unexpected condition on {parent} -> {child}"
    _check_minimum_versions({name: Version(_one(packages, name)["version"]) for name in MINIMUM})


@pytest.mark.parametrize(
    "name,prior",
    [
        ("nltk", "3.10.0"),
        ("pillow", "12.3.0"),
        ("certifi", "2026.7.22"),
        ("urllib3", "2.7.0"),
        ("setuptools", "83.0.0"),
    ],
)
def test_locked_runtime_rejects_each_former_pin(name, prior):
    packages = _read("uv.lock")["package"]
    _check_cpu_paths(packages)
    _one(packages, name)["version"] = prior
    with pytest.raises(AssertionError, match=name):
        _check_cpu_paths(packages)


def test_setuptools_is_conditional_on_the_chex_path():
    packages = _read("uv.lock")["package"]
    _check_cpu_paths(packages)
    edge = _one(_one(packages, "chex")["dependencies"], "setuptools")
    del edge["marker"]
    with pytest.raises(AssertionError, match="chex -> setuptools"):
        _check_cpu_paths(packages)


@pytest.mark.parametrize("version", sorted(PROFILES))
def test_isolated_python_profiles_keep_reviewed_floors(version):
    # These Linux CPU diagnostics install their own wheels and never consult uv.lock.
    major, minor = version
    profile = ROOT / "scripts" / f"python-portability-{major}.{minor}.txt"
    versions = {}
    for row in profile.read_text(encoding="utf-8").splitlines():
        if not row.strip() or row.lstrip().startswith("#"):
            continue
        raw, _, digest = row.partition(" --hash=sha256:")
        requirement = Requirement(raw)
        assert requirement.url and requirement.marker is None
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        wheel = Path(urlsplit(requirement.url).path).name
        name, pinned, _, _ = parse_wheel_filename(wheel)
        assert name == canonicalize_name(requirement.name) and name not in versions
        versions[name] = pinned
    _check_minimum_versions(versions)
    del versions["nltk"]
    with pytest.raises(AssertionError, match="nltk"):
        _check_minimum_versions(versions)


def _check_install_floor(dependencies, name):
    marker = "; python_version >= '3.12'" if name == "setuptools" else ""
    reviewed = Requirement(f"{name}>={MINIMUM[name]}{marker}")
    matches = [req for req in map(Requirement, dependencies) if canonicalize_name(req.name) == name]
    assert matches == [reviewed], f"expected one {reviewed} for ordinary installs"


@pytest.mark.parametrize("name", sorted(MINIMUM))
def test_ordinary_install_enforces_the_reviewed_floor(name):
    dependencies = _read("pyproject.toml")["project"]["dependencies"]
    _check_install_floor(dependencies, name)
    edge = _one(_one(_read("uv.lock")["package"], "ailm")["dependencies"], name)
    expected = "python_full_version >= '3.12'" if name == "setuptools" else None
    assert edge.get("marker") == expected
    others = [item for item in dependencies if canonicalize_name(Requirement(item).name) != name]
    for broken in (others, [*others, f"{name}>=0"], [*dependencies, f"{name.upper()}>=0"]):
        with pytest.raises(AssertionError, match=name):
            _check_install_floor(broken, name)


def test_ordinary_install_preserves_the_setuptools_marker():
    dependencies = _read("pyproject.toml")["project"]["dependencies"]
    _check_install_floor(dependencies, "setuptools")
    others = [
        item for item in dependencies if canonicalize_name(Requirement(item).name) != "setuptools"
    ]
    without_marker = [*others, f"setuptools>={MINIMUM['setuptools']}"]
    with pytest.raises(AssertionError, match="setuptools"):
        _check_install_floor(without_marker, "setuptools")


def assert_declared_requirements(project, emitted):
    """Compare parsed PEP 508 requirements, retaining markers, extras and multiplicity."""
    expected = [Requirement(item) for item in project["dependencies"]]
    for extra, requirements in project["optional-dependencies"].items():
        for item in requirements:
            dependency = Requirement(item)
            condition = f"({dependency.marker}) and " if dependency.marker else ""
            dependency.marker = Marker(f"{condition}extra == '{extra}'")
            expected.append(dependency)
    assert Counter(map(Requirement, emitted)) == Counter(expected), "Requires-Dist differs"


def test_distribution_contract_distinguishes_markers_and_repeated_requirements():
    project = {
        "dependencies": ["setuptools>=84.2.1; python_version >= '3.12'"],
        "optional-dependencies": {"dev": ["pytest"]},
    }
    emitted = ['pytest; extra == "dev"', 'setuptools>=84.2.1; python_version >= "3.12"']
    assert_declared_requirements(project, emitted)
    for broken in (emitted[:1], [*emitted, emitted[1]], [emitted[0], "setuptools>=84.2.1"]):
        with pytest.raises(AssertionError, match="Requires-Dist differs"):
            assert_declared_requirements(project, broken)
