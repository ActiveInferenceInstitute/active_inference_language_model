# AILM documentation

## Start here

- **Run the model.** Follow the [quick start](guides/quickstart.md) for the
  locked environment and a first run. Use [troubleshooting](guides/troubleshooting.md)
  if a command fails.
- **Understand the model.** Read the [project overview](../README.md), then the
  [governing hierarchy](design/hierarchy.md) and [glossary](reference/glossary.md).
- **Audit a claim.** Use the [claims ledger](../data/claims.json),
  [equation-to-code map](reference/formalism_map.md), and
  [decision chronology](provenance/decisions.md).
- **Make a change.** Read the [contributor instructions](guides/agent_instructions.md),
  [repository rules](../AGENTS.md), and [docs rules](AGENTS.md).

## Current entry points

| Need | Start with |
| --- | --- |
| Understand belief, parameter, and policy updates | [What Active Inference contributes](../README.md#what-active-inference-contributes) |
| Run connected inference or bounded next-word generation | [Connected runtime API and CLI](design/connected_runtime.md#active-generation-and-invocation) |
| Interpret the reported GUM comparison | [Manuscript result](manuscript/04_results.md) and [input provenance](provenance/sources.md#ud-english-gum-connected-evaluation-input) |
| Inspect model components and the separate L3-to-L1g demo | [Browser interface inventory](../src/ailm/dashboard/README.md#one-dashboard-url-with-an-optional-server-free-export) |
| Assess speech boundaries and formal guarantees | [Speech boundary](design/speech_boundary.md) and [Lean proof scope](reference/lean.md) |

## Documentation by topic

| Topic | Index |
| --- | --- |
| Install, run, troubleshoot, and contribute | [Guides](guides/README.md) |
| Package boundaries, gate design, and test controls | [Development](development/README.md) |
| Hierarchy, connected runtime, and adopted scientific decisions | [Design](design/README.md) |
| Symbols, formalism, configuration, and outputs | [Technical reference](reference/README.md) |
| Claim recording, rendering, and release qualification | [Methods](method/README.md) |
| Source custody and historical records | [Provenance](provenance/README.md) and [development history](provenance/development_history.md) |
| Paper source and assembly | [Manuscript](manuscript/README.md) |
| Generated documents and their producers | [Generated documentation](_generated/README.md) |

The [file index](documentation-index.md) lists the documents by path.
Published manuscript editions also cite the historical paths for the
[decision log](decisions.md), [extension protocols](extension_protocols.md),
and [GNN composition reference](gnn_composition.md).

## Gates and CI

Run a single arm with `.venv/bin/python -I -S scripts/verify_release.py <arm>`.
The [gate reference](reference/hosted_ci.md) identifies which checks run locally
and in each hosted job. The [generated gate report](_generated/gate_arms.md)
records measured arm times. The [release checklist](method/release_checklist.md)
identifies the complete publication prerequisites.

The [gate design](development/gate_design.md) defines `VACUOUS`, `UNREACHABLE`,
`ABOVE_REFERENCE`, `UNAUDITED`, `BRACKETED_BOUND`, and `BRACKETED_REFERENCE`.

## Manuscript source files

- [Published edition](manuscript/README.md#published-edition) provides the DOI,
  release assets, and the path to the checkout's PDF snapshot.
- [Section and supplement index](manuscript/README.md#sections) links to the
  authored manuscript and its supporting files.
- [Rendering instructions](manuscript/README.md#rendering) describe the
  docxology/template sidecar route. [Release qualification](method/release_checklist.md)
  covers the evidence and checks for publication.

## References in the retained measurement

The connected GUM report records hashes of its model descriptions, Python sources and input metadata. Even a moved path in a docstring changes the recorded bytes. Follow these short routes when reading an earlier measurement.

- [Decisions](decisions.md) leads to the numbered entries cited in the models.
- [Gate design](gate_design.md) explains how to specify a falsifiable stage test.
- [Extension protocols](extension_protocols.md) links the published paper to the current guide. Check which proposed experiments have measurements and which still need a test.
- [GNN composition](gnn_composition.md) links the published paper to the current guide. Compare the placement of transitions and emissions with the declarations in the model.
- [Troubleshooting](troubleshooting.md) includes the JAX and CUDA installation guidance.

When reorganizing the guides, update these routes and verify the retained report with `tests/test_connected_publication_metadata.py`. Preserve the report and measurement inputs together. Record changes to the computation as a separate measurement.

## Repository resources

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) ·
[Code of conduct](../CODE_OF_CONDUCT.md) · [Citation](../CITATION.cff) ·
[Licenses](../LICENSE) · [Third-party notices](../THIRD_PARTY_NOTICES.md) ·
[Source distribution](../SOURCE_DISTRIBUTION.md) · [Change log](../CHANGELOG.md) ·
[InstituteOS metadata](../.aii/README.md)

## Which words entered the evaluation?

Find the letter-to-phone comparison in the
[model methods](manuscript/03_methods.md). Then follow the
[sampling audit](manuscript/98_supplement_audit_trails.md) from a prefix
of the alphabetically sorted held-out pairs to an evenly spaced sample.
Compare the word initials covered by each selection and its margin against
the full held-out set. A reproducible sample can still distort the margin.
