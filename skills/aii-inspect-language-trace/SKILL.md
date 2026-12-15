---
name: aii-inspect-language-trace
description: "Run the offline AILM demo or connected language runtime and interpret trace events, local predictions, and out-of-vocabulary handling."
---


# Inspect an active inference language-model trace

Use the pinned Active Inference Language Model source and its documented project interpreter. Familiarity with a prior, a predicted observation, and a posterior helps. Use `aii-discrete-perception` as an optional exercise. Start with synthetic, non-sensitive text. [AILM quickstart](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/guides/quickstart.md)

## Procedure

1. Choose whether to inspect retained gate outcomes, run the local grapheme-to-phoneme demo, or record new connected-runtime trace events. Check the pinned runtime, task scope, and input mode before execution.
2. Use synthetic text and the documented local runtime. For any further provider-backed or corpus execution, establish the required authorization and data boundaries separately.
3. Keep the retained ledger, new decode, and connected trace separately identified in the report.

## Interpret a trace

1. Pick one event and identify its prior, prediction, observation, and posterior. Describe the observation visible at that event, the level or clock, and what changed. Record the event count and token coverage alongside the excerpt.
2. Where the trace provides separate letter loss and word loss, identify their own scopes. For an out-of-vocabulary token the full word loss can be `null` with `word_loss_status: infinite_oov`. Retain that status in the report and avoid averaging only covered tokens unless the measure explicitly asks for that.
3. For structured input, use only lowercase ASCII word forms and optional upper-level tags available before the spelling observation. Record whether you supplied tags. When comparing raw and structured traces, apply the same declared information boundary to both. [Connected input and clock contract](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/design/connected_runtime.md)

Report the source revision, runtime, input mode, and run scope. Each execution establishes only the results observed for its specified instance. The project has separate environment, source, formal verification, corpus, and publication gates with their own qualification requirements. [AILM release checklist](https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/method/release_checklist.md)

## Record one trace without transferring its claim

For the local `science` demo, the retained decode has seven positions and top phones `S K IY AH N K EH`. Record the input characters, position indexes, top phones and their reported probabilities. Confirm the number of rows and label these values as model outputs for this word. A pronunciation accuracy estimate would need reference labels and a declared sample.

For the connected reference, report only the events and inputs available in the separately scoped trace. Retain the count of uncovered words and their explicit loss status. Keep any verified offline result even when a connected trace is unavailable.

## First check

Use the retained offline decode of `science` and return seven rows with the observed grapheme, position and top phone. For a nearby comparison, distinguish a per-letter result from a connected trace's word-loss record. If the latter has `word_loss_status: infinite_oov`, keep its coverage count and null loss in the result. An offline output cannot be substituted for the missing connected observation.

## Choose a reference

- [Inspect the offline G2P demonstration](references/offline-g2p.md). Check what the retained gate rows and local grapheme-to-phoneme decode each establish.
- [Inspect a connected-runtime trace](references/connected-trace.md). Read the local synthetic example and keep the result separate from the offline receipt.

## Inputs

- AILM source checkout and documented environment
- Synthetic text or structured observations

## Expected outputs

- Local trace showing prior, prediction, observation, and posterior
- Interpretation of coverage and any unmeasured scores

## Sources

- <https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/guides/quickstart.md>
- <https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/design/connected_runtime.md>
- <https://github.com/ActiveInferenceInstitute/active_inference_language_model/blob/4362573bdd4f6738f06b634a0e70f180d3b8062d/docs/method/release_checklist.md>
