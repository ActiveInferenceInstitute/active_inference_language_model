# Connected figure test source

The connected figure controls use the report and ledger checked in at
`270e8af32e747fcbb3935b490868baa1c74acd69` (tree
`e9036e7a554a1c8f35f6d16be3686beff712d2da`). Its publication declaration,
report, ledger, portable package archive, registration files, Python sources,
models, lockfile and package configuration are in
`connected-render-source.tar.xz`. The fixture verifies the archive SHA-256
`81d7e930437f997cd8ebca134583b6b60f5b8cc25192f1cbf83a95818e533768` before
reading it. The report, ledger and portable package archive have
independent pins in `tests/connected_render_evidence.py`. The authenticated
report supplies the SHA-256 values for the shared count artifacts and corpus. Its original package digest is verified by the existing
publication-URL bridge.

The widened table recorded the decision log's original path. The documentation
move changed that path in the checkout. The fixture reverses that single field
in memory and checks the complete table against the independently pinned
report before writing a temporary copy. A changed observation must fail.
Neither the checkout table nor its generator changes. The connected layout,
legend and rule checks use the same authenticated inputs.

The tests run the current renderer against those historical inputs in a temporary
directory. The current-source reconciliation tests use their normal project root.
No Git history or network connection is needed for either the fixture or its
rendering tests. To reproduce the compressed fixture from a checkout containing
the public source commit, run this from the repository root.

```sh
python3 - <<'PYTHON'
import hashlib
import json
import lzma
import subprocess
from pathlib import Path

commit = "270e8af32e747fcbb3935b490868baa1c74acd69"
report = json.loads(subprocess.check_output(
    ["git", "show", f"{commit}:output/reports/connected_gum.json"]
))
paths = {name for name in report["execution_binding"] if not name.startswith(("data/", "vendor/"))}
paths.update({
    "data/publication_derivative.json", "data/publication_sources.json", "data/claims.json",
    "data/connected_gum/input_manifest.json", "data/connected_gum/protocol.json",
    "output/reports/connected_gum.json",
})
tar = subprocess.check_output(
    ["git", "-c", "tar.umask=0002", "archive", "--format=tar", commit, "--", *sorted(paths)]
)
archive = lzma.compress(tar, preset=6)
assert hashlib.sha256(archive).hexdigest() == "81d7e930437f997cd8ebca134583b6b60f5b8cc25192f1cbf83a95818e533768"
Path("tests/fixtures/connected-render-source.tar.xz").write_bytes(archive)
PYTHON
```
