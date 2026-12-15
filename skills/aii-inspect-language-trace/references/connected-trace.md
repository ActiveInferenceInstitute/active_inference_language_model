# Inspect a connected-runtime trace

Use the [connected input and clock contract](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/design/connected_runtime.md) at the pinned source. Review the local configuration and input mode first. For a separately scoped local trace using synthetic text, follow the pinned setup and use the project interpreter.

```sh
uv sync --locked
.venv/bin/python scripts/run_connected_ailm.py --text "the man." --trace
```

Inspect one event for its clock or level, prior, predicted observation, actual observation, and posterior. Report input mode, event count, token coverage and out-of-vocabulary handling at their actual scopes. The public catalog connects this example to the upstream instructions. A trace receipt for the connected route requires a separate matching run.

If the execution needs a provider, corpus access, credentials, or non-public text, confirm the applicable permissions and data boundary before running it. Report only findings from the documented inputs and environment, or explain which trace fields you would need if execution is unavailable.

## Keep coverage attached to a sequence statistic

If a trace has one uncovered word, retain its token position, vocabulary status and loss marker. Report the numerator and denominator for any finite covered-token summary. A mean over covered words alone measures that subset. Compare it with a second run only after establishing the same evaluation scope and the treatment of uncovered items in both. A token with unavailable word loss can still have useful letter-level observations.
