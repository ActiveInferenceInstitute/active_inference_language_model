# Inspect the offline G2P demonstration

Follow the [pinned AILM quickstart](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/guides/quickstart.md) for the exact Python and uv setup. From that reviewed source checkout, run the maintained offline demo with the project interpreter.

```sh
uv sync --locked
.venv/bin/python -m ailm
```

Distinguish the retained gate rows from the new local grapheme-to-phoneme decode. The catalogue receipt `ailm-public-quickstart` reports eight retained rows, agreement with the Stage 1 ledger, and seven live letter positions for `science`. Its recorded top phones are `S K IY AH N K EH` for those positions. Compare like with like at the recorded revision and log any difference before claiming replay agreement.

Record the command, revision, actual interpreter, runtime, input and trace output. If the reviewed local environment is unavailable, report the retained observation and skip the execution claim.

## Keep a comparable row for each letter

Record the input word and normalization, followed by one row per position with the observed grapheme, top phone, top probability and any reported missing value. Compare the same positions at the same input and source revision. Use the total number of positions to make coverage visible and retain raw trace output for later inspection.

A top probability measures what the model assigned to one phone. A claim about pronunciation agreement also needs a labeled reference, a rule for aligning phones and a denominator for any words or positions excluded from the comparison.

## Check the axis before interpreting top phones

Read the position and symbol labels from the trace together. Verify one normalized row and recompute its highest-weight phone using those labels. Report a tie when equally weighted phones share first place. Compare positions only after matching tokenization and configuration. A top-phone sequence from the CPU run cannot establish a verdict for a connected runtime.
