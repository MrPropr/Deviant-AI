# Environment Reproducibility

## Historical experiment environment

The public repository records model identifiers, quantization, compute dtype,
decoding settings, seeds, and token budgets for the completed experiments. It
does not establish every package version, CUDA component, GPU driver, dataset
revision, model revision, tokenizer revision, or chat-template revision used
in the historical runs.

A `pip freeze` produced today would describe a new validation environment, not
the historical experiment environment, so this repository does not present
one as a historical lockfile. Exact recovery would require the original
private run metadata or Colab/runtime state. That work is
`BLOCKED_PRIVATE_INPUT`.

## Current validation environment

The public CI installs `requirements.txt` and the project package, runs
`python -m pip check`, executes the public test suite, compiles `src` and
`tests`, and checks the pull-request diff for whitespace errors. This validates
the current public code and aggregate artifacts; it does not rerun model
generation or reconstruct historical scientific environments.

## Revision support for future runs

`src.prepare_dataset` accepts an optional `--dataset-revision` and forwards it
to `datasets.load_dataset`. The central config records
`datasets.dataset_revision: null` because the historical dataset revision is
not known publicly; this is prospective support rather than a reconstructed
historical pin. Local model configs may optionally specify:

```yaml
model:
  model_revision: "<immutable revision>"
  tokenizer_revision: "<immutable revision>"
```

When omitted, the fields remain null for backward compatibility; the
repository does not invent historical pins. `src.run_local_model` forwards
configured revisions to the model and tokenizer loaders and writes an ignored
`<output>.meta.json` sidecar containing:

- requested and resolved revisions when available;
- config and input basenames plus SHA-256 hashes;
- model, run, quantization, dtype, and generation settings;
- a chat-template SHA-256 hash when a tokenizer was loaded;
- Python and relevant package versions;
- CUDA availability and GPU name when checked.

The sidecar contains no absolute paths, prompt or response text, scenario or
response identifiers, annotations, continuations, token IDs, or logits.
Resume mode rejects mismatched hashes, revisions, generation settings, model,
or run metadata without printing private values.

These controls improve prospective reproducibility. They do not retroactively
identify the environment used for already published tables.

## Seed roles

`experiment.dataset_sampling_seed` controls the fixed scenario sample.
`inference.seed` in each model config controls deterministic generation for
that model run. When no explicit `--run-id` is supplied, the local runner uses
the resolved model slug and actual inference seed:
`pilot_{model_slug}_seed{seed}`. Existing published results were not
recalculated by this naming correction.
