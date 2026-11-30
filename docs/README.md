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

## Gates and CI

Run a single arm with `.venv/bin/python -I -S scripts/verify_release.py <arm>`.
The [gate reference](reference/hosted_ci.md) identifies which checks run locally
and in each hosted job. The [generated gate report](_generated/gate_arms.md)
records measured arm times. The [release checklist](method/release_checklist.md)
identifies the complete publication prerequisites.

The [gate design](development/gate_design.md) defines `VACUOUS`, `UNREACHABLE`,
`ABOVE_REFERENCE`, `UNAUDITED`, `BRACKETED_BOUND`, and `BRACKETED_REFERENCE`.

## Manuscript source files

The [manuscript directory](manuscript/README.md) records assembly and render
rules. The [source syntax](manuscript/SYNTAX.md) and
[publication status](manuscript/MANUSCRIPT_STATUS.md) describe the paper inputs
and qualification. Read its [abstract](manuscript/00_abstract.md),
[introduction](manuscript/01_introduction.md), [background](manuscript/02_background.md),
[methods](manuscript/03_methods.md), [results](manuscript/04_results.md),
[discussion](manuscript/05_discussion.md), [related work](manuscript/06_related_work.md),
[reproducibility](manuscript/07_reproducibility.md), and
[conclusion](manuscript/08_conclusion.md).

The supplements cover [audit trails](manuscript/98_supplement_audit_trails.md),
[channel factorial design](manuscript/98_supplement_channel_factorial.md),
[complexity](manuscript/98_supplement_complexity.md),
[external benchmarks](manuscript/98_supplement_external_benchmarks.md),
[Lean proofs](manuscript/98_supplement_lean.md), and
[statistical methods](manuscript/98_supplement_statistics.md). The
[references section](manuscript/99_references.md) and
[LaTeX preamble](manuscript/preamble.md) are renderer inputs.

## Repository resources

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) ·
[Code of conduct](../CODE_OF_CONDUCT.md) · [Citation](../CITATION.cff) ·
[Licenses](../LICENSE) · [Third-party notices](../THIRD_PARTY_NOTICES.md) ·
[Source distribution](../SOURCE_DISTRIBUTION.md) · [Change log](../CHANGELOG.md) ·
[InstituteOS metadata](../.aii/README.md)
