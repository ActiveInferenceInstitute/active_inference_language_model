# Research and publication methods

| Task | Guide |
| --- | --- |
| Write prose or record a measured claim | [Style guide](style_guide.md) |
| Generate the source-bound manuscript and publication formats | [Rendering pipeline](rendering_pipeline.md) |
| Qualify a release and confirm its acceptance evidence | [Release checklist](release_checklist.md) |
| Replay the reviewed edition from its frozen sources | [Publication derivative](publication_derivative.md) |
| Look up exploratory proposals, comparators, and falsifiers | [Historical research queue](research_queue.md) |

## Check publication prerequisites

Run these checks from the repository root with the project's locked Python environment.

```bash
.venv/bin/python scripts/record_connected_gum_claims.py --validate-only
.venv/bin/python -I -S scripts/verify_figure_provenance.py --commit HEAD
.venv/bin/python scripts/verify_network_claim_bindings.py
```

The first command authenticates the registered connected GUM inputs and reports
which frozen population the scorer would use. The second compares the committed
figure receipt with the source files from the selected commit. The third checks
the retained network-call store and binding receipts. The full release procedure
also checks the configured local probes, regenerates outputs, and validates the
rendered edition. [Release checklist](release_checklist.md#preconditions)

The connected GUM correction has its own evidence and edition review. Start
with the original release for the historical result and issue 41 for the work
required to qualify the correction. [Published v1.0.0 edition](https://github.com/ActiveInferenceInstitute/active_inference_language_model/releases/tag/v1.0.0) · [Corrective publication issue](https://github.com/ActiveInferenceInstitute/active_inference_language_model/issues/41)

[Manuscript sources](../manuscript/README.md) · [Documentation hub](../README.md)
