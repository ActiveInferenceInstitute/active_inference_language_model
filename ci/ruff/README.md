# Maintenance Ruff

This directory pins the read-only Ruff tool used to review the working
checkout. Its environment installs only Ruff and uses the repository's
existing lint and format configuration. The release verifier continues to
use the Ruff version in the authenticated root lock.

Run these commands from the repository root.

```sh
uv sync --locked --project ci/ruff --python 3.12
ci/ruff/.venv/bin/ruff check --no-cache src scripts tests
ci/ruff/.venv/bin/ruff format --check --no-cache src scripts tests
```

Dependabot maintains this tool separately. Its GitHub updater needs the
manifest and lock outside `.github/` to open uv update pull requests.
Scheduled version pull requests
for the root lock are paused because changing the lock requires release
qualification. GitHub handles security updates under a separate limit.
The runtime, build and testing changes grouped in #77 still require their
own qualification against the recorded evidence.

For a historical replay, use the exact source revision and execution
inputs identified by the applicable publication receipt. The
[publication derivative procedure](../../docs/method/publication_derivative.md)
continues to verify that source and the original measurement separately.
The ordinary [output refresh](../../docs/reference/hosted_ci.md) still applies
after changes to the current maintenance branch land.
