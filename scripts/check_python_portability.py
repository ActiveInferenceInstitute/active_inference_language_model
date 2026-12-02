"""Check the real PyMDP CPU backend in an isolated newer-Python environment."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {(3, 14), (3, 15)}
SMOKE_TESTS = (
    "tests/test_pymdp_smoke.py::TestADependenciesShape",
    "tests/test_pymdp_smoke.py::TestEmpiricalPriorCoupling",
    "tests/test_pymdp_smoke.py::TestNoUpdateAMethod",
    "tests/test_pymdp_smoke.py::TestInferPoliciesOutput",
    "tests/test_pymdp_smoke.py::TestVerifyFunctionFailurePaths",
    "tests/test_pymdp_smoke.py::TestAllSmokeTests",
    "tests/test_stage0_gate.py::TestStage0PymdpSmoke",
)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    version = sys.version_info[:2]
    if sys.implementation.name != "cpython" or version not in PROFILES:
        sys.exit("Run this check with CPython 3.14 or 3.15.")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        sys.exit("The CPU wheel profiles require Linux x86-64.")
    uv = shutil.which("uv")
    if uv is None:
        sys.exit("Install uv and make it available on PATH.")

    requirements = ROOT / "scripts" / f"python-portability-{version[0]}.{version[1]}.txt"
    env = os.environ.copy()
    for name in (
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    ):
        env.pop(name, None)
    env.update(PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu")
    uv_command = [uv, "--no-config"]

    with TemporaryDirectory(prefix="ailm-python-portability-") as directory:
        scratch = Path(directory)
        venv = scratch / "venv"
        python = str(venv / "bin" / "python")
        for name in ("tmp", "mpl"):
            (scratch / name).mkdir()
        env.update(
            TMPDIR=str(scratch / "tmp"),
            MPLCONFIGDIR=str(scratch / "mpl"),
            XDG_CACHE_HOME=str(scratch / "xdg-cache"),
            UV_CACHE_DIR=str(scratch / "uv-cache"),
            UV_LINK_MODE="hardlink",
            UV_PYTHON_DOWNLOADS="never",
        )
        try:
            for command in (
                [*uv_command, "venv", "--no-project", "--python", sys.executable, str(venv)],
                [
                    *uv_command,
                    "pip",
                    "sync",
                    "--python",
                    python,
                    "--no-index",
                    "--only-binary",
                    ":all:",
                    "--require-hashes",
                    str(requirements),
                ],
                [*uv_command, "pip", "check", "--python", python],
                [
                    python,
                    "-B",
                    "-m",
                    "pytest",
                    "-q",
                    "--no-cov",
                    "-p",
                    "no:cacheprovider",
                    "--basetemp",
                    str(scratch / "pytest"),
                    *SMOKE_TESTS,
                ],
            ):
                subprocess.run(command, cwd=ROOT, env=env, check=True)
        except subprocess.CalledProcessError as error:
            return error.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
