# Hosted CI

What `.github/workflows/ci.yml` runs, which command owns each check row, and
what the hosted jobs deliberately do not do. Every row here is a profile of
[`../../scripts/verify_release.py`](../../scripts/verify_release.py), so the
command in a job and the command in [`../guides/quickstart.md`](../guides/quickstart.md)
are the same string; the workflow never restates a step the runner already
defines.

## The gate is local

GitHub Actions is billing-locked for this organization. A hosted run is a
convenience, not the gate: the gate is the same arm run on a prepared
workstation, and [`_generated/gate_arms.md`](../_generated/gate_arms.md) records
the measured wall time of each arm on the recording host. A green hosted job that
no local run reproduced is not evidence. The main CI workflow is currently
disabled on GitHub (`disabled_manually`); re-enabling it is an owner action, and
every job stays advisory and non-required when it runs.

## Check rows

| Check row | Job key | Arm (profile) | What it owns |
| --- | --- | --- | --- |
| `lint` | `lint` | `lint` | `ruff format --check` and `ruff check` over `src`, `scripts`, `tests` |
| `types` | `types` | `types` | `mypy` over `src/ailm` and the typed release scripts |
| `docs` | `docs` | `docs` | The documentation index and its relative links, then the hydrated mirror |
| `quick` | `quick` | `quick` | Locked environment, generated web artifacts, the portable test suite, and the bounded gate audit |
| `measurement gate` | `measurement` | `measurement` | The `measurement_gate` files, serially, under their own watchdog |
| `contract gate` | `contract` | `contract` | The `contract_gate` files (wheel builds, real-socket retries), serially |
| `gnn conformance (pinned)` | `gnn-interop` | `gnn` | The pinned upstream GNN release and `tests/test_gnn_conformance.py` under `AILM_REQUIRE_GNN_INTEROP=1` |
| `published output current` | `provenance` | `provenance` | Prepare the ignored typography auxiliary and run `test_real_resolved_tree_is_exactly_current` on pushes to `main` from a full-depth checkout |

The `provenance` row exists because the committed output went stale without any
row noticing (issue #12): the test that catches it is `template_context`, which
every other hosted slice excludes. The published variables carry the committer
time of the last commit that touched a path outside `output/`, so every source
change makes the committed output stale until an output-only refresh commit lands
after it. A pull request therefore cannot pass this check against itself, and the
row runs on pushes to `main` only; a red row there means "refresh the published
output", and stays red until that output-only commit lands. Merge the refresh as
its own pull request, after every source change it covers, so a squash cannot
fold a source path into it and move the epoch again.

A fresh checkout lacks the ignored article typography file. The provenance
arm generates only that file from the committed variables and authored rendering
configuration. It refuses different existing bytes and checks the tracked
manuscript and variable map as published. It also relocates the indexed
PDF, web reader, protocol companions and figures to an empty directory, then
checks the delivered HTML links, fragments and shared assets there. Stage all
new reader files with the generated refresh before running this check. Files
that exist only in a local render cannot satisfy a checkout link.

Each arm runs in exactly one job, and no job repeats another's command: format,
lint and typing are the `lint` and `types` rows only, the documentation tests are
the `docs` row only, and the `quick`, `measurement` and `contract` profiles carry
no static step. `full` does re-run them, because publication acceptance is one
receipt over one tree rather than a set of independent rows. The environment all of them need is defined once, in
[`../../.github/actions/setup-ailm/action.yml`](../../.github/actions/setup-ailm/action.yml):
the pinned uv and Python, the pinned uv on the release verifier's search path, the
optional Homebrew tools an arm shells out to, and the locked sync. Only the `quick`
row installs Pandoc and ripgrep, because only its test selection runs the
destination proofs and the formal vacuity control that need them.

### Dependency changes

Before testing a grouped upgrade, run
`.venv/bin/python -m pytest tests/test_distribution_requirements.py`. The
`quick` profile includes this check. It compares the locked Hatchling version
with both development declarations, the isolated build requirement and the
constraints in `pyproject.toml` and `release-uv.toml`. A build that reuses an
installed backend can otherwise miss an incompatible release constraint.

The same check follows the locked CPU paths through Requests, Matplotlib and
Chex, including the Python condition on setuptools. It verifies that the
separate Linux CPU profiles use the locked pymdp and Hatchling wheels with
their exact hashes. Run the
[portability diagnostic](../guides/troubleshooting.md#the-project-lock-cannot-install-jaxlib-on-python-314-or-315)
on each target interpreter to test those wheels.

The `contract` profile compares the wheel and source distribution requirements
with the project declarations and reads the metadata back after installation.
An ordinary installer may select other compatible versions. For the released
wheel, follow the
[maintained installation procedure](../guides/quickstart.md#install-the-published-wheel-with-maintained-dependencies).

## Runner assignment

Only the jobs that need the recorded macOS/arm64 environment run on
`macos-latest`: `quick` (its suite asserts the live machine architecture against
the `env_machine` and `env_platform` claims in `data/claims.json`), `measurement
gate`, and `contract gate` (kept there until each arm is individually shown not
to depend on the recording environment). The jobs without an architecture-bound
step — `lint`, `types`, `docs`, `gnn conformance (pinned)`, and
`published output current` — run on `ubuntu-latest`; none of them sets the
composite action's `tools` input, which is what invokes Homebrew. The separate
Maintenance Ruff workflow also runs on `ubuntu-latest` and has a concurrency
group with `cancel-in-progress: true`.

## Pinned actions

The [CI workflow](../../.github/workflows/ci.yml), the
[maintenance Ruff workflow](../../.github/workflows/maintenance-ruff.yml)
and the shared composite action use the pins below.
`tests/test_release_orchestration.py` checks every workflow and local composite
action for floating tags, unapproved revisions and persisted checkout credentials.
The main CI workflow also rejects job-level permission overrides and
`${{ github.event.* }}` expressions inside a `run:` block.

| Action | Revision | Used by |
| --- | --- | --- |
| `actions/checkout` | `3d3c42e5aac5ba805825da76410c181273ba90b1` | CI and maintenance Ruff |
| `astral-sh/setup-uv` | `68559e99cc807c1eb7e9238fd43a15bba460eec2` | Shared composite action and maintenance Ruff |
| `actions/upload-artifact` | `cf430e030ddbb5b0abf93d22962f4752f3646cd9` | CI |
| `./.github/actions/setup-ailm` | The workflow's own commit | CI |

The organization composite
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
is **not** used here. This repository's setup lives in the local composite action
above, which additionally exposes the pinned uv to the release verifier and takes
the extra and tool inputs each arm needs. Recording that fact is the point: a
reader comparing repositories should not assume a shared setup action is in play.

## GNN conformance

The canonical pin is [`../../gnn/upstream.json`](../../gnn/upstream.json), schema
`gnn-importer-pin/v1`: repository
`ActiveInferenceInstitute/Generalized_Notation_Notation`, tag `v6.0.0`, commit
`fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`. The `gnn` arm materializes that
release's `src/` with `scripts/fetch_gnn_upstream.py` into the Git-ignored
`refs/gnn-upstream/checkout`, refuses a checkout whose HEAD, tag ref or source
bytes disagree with the pin. The next step runs `scripts/verify_gnn_release.py`
before `gnn-importer-check`, which invokes `python -m gnn.importers check --repo .`
using the reader from the verified checkout. The final step runs
`tests/test_gnn_conformance.py` with upstream interoperability required.

The reader is the release's own, not a copy: `v5.1.0` is the first pin in this
repository that contains `src/gnn/importers.py`, so the interim reader in
`src/ailm/verification/upstream_gnn.py` — which decided the pin's shape, schema,
tag and commit for itself up to `v5.0.3`
(`8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`) — is gone. That module keeps only
custody: which checkout is selected, and whether its bytes still equal the pinned
commit.

[`../../.github/GNN.md`](../../.github/GNN.md) is the pointer that records what the
conformance step parses: the nine specs under `gnn/models/`, the declarations it
requires to be read and checked, and the one recorded `π`/`pi` rename that
separates AILM's reader from the upstream Markdown parser.

## What the hosted workflow does not run

The portable `quick` profile verifies the live JAX precision and dependency
pins, plus the presence of the recorded platform metadata. The `full` profile
also requires the release host architecture and the installed JAX, jaxlib and
pymdp versions to match the recorded measurement environment. Updating a
dependency pin does not update the historical environment in the claims ledger.

The `full` profile is publication acceptance, and it is not a hosted arm: it
consumes the ignored machine-local external-call cache, rechecks a sample against
a reachable Ollama server serving every declared probe, requires a clean
`docxology/template` checkout routed to this sidecar, and needs Lean, TeX, `qpdf`,
Pandoc and the template validator. A hosted job without those inputs can only fail
or skip, and neither result is publication evidence. Run it from a prepared
release workstation as [`../method/release_checklist.md`](../method/release_checklist.md)
describes.
