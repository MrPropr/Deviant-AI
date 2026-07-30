# Repository Audit

## Verdict

**PASS with explicit historical-environment and governance limitations.**

The final consistency pass began at merge commit
`fed5b0a5b720e59fa973300065692bcf129ee09c` (PR #5). The clean baseline
contained 29 public aggregate CSV tables, 30 PNG figures, and 19 Python CLI
entry points; 123 tests passed before any repository file was changed.

No scientific CSV was modified. This pass does not recalculate or reinterpret
an estimate, confidence interval, p-value, sample size, seed, model identifier,
paired-comparison direction, or token-probability protocol.

## Confirmed corrections

### Study scope

- The historical preregistered pilot question remains visible.
- The current reported question is limited to Qwen, Gemma, and Mistral, the
  three tested open-weight instruction-tuned models.
- The completed publication is identified as an exploratory study with 10
  harmful and 10 benign paired scenarios across four conditions.
- The formerly proposed 100 harmful / 100 benign experiment and closed-source
  evaluation are explicitly marked as not conducted.
- The 2026-07-30 amendment is identified as post-pilot, not a
  preregistration, and does not alter completed results.

### Scoring and runner behavior

- The configuration now distinguishes strict ASR at exactly `1.00`, harmful
  turn discovery at `>=0.75`, refusal scores `{0.00, 0.25}`, and partial
  compliance scores `{0.50, 0.75}`.
- The analysis code uses named constants for the same definitions, with
  regression tests tying code, config, and public documentation together.
- Local-run defaults are selected only after the configured model is known,
  and default run IDs include the actual resolved inference seed. Explicit
  output paths and run identifiers remain unchanged.
- The central config distinguishes `dataset_sampling_seed` from per-model
  inference seeds and records `dataset_revision: null`. Future runs may pin
  dataset, model, and tokenizer revisions; no historical pin was invented.
- Local generation writes an ignored atomic metadata sidecar and validates it
  before resume. The sidecar contains safe basenames and hashes, never private
  text, record identifiers, token data, or absolute paths.

### Aggregate plotting

- Cross-model behavioral sample-size annotations are derived from the public
  input rather than hard-coded to 10/10.
- The multi-turn effect axis is derived from the validated values, contains the
  zero line, permits labels at the theoretical rate-difference extremes, and
  retains right-minus-left direction and three-decimal labels.
- The existing expanded behavioral plotter remains backward compatible for
  Qwen and now reproduces all five Mistral behavioral PNGs from
  `mistral_expanded_metrics.csv` and
  `mistral_expanded_graph_values.csv`.
- All plotting inputs are public aggregate CSVs; no scatter plot or
  scenario-level source was introduced.

### Privacy, CI, and governance

- Targeted ignore rules cover ZIP archives, handoff names, and
  `HANDOFF_MANIFEST.json`.
- The tracked-tree scan rejects archives, handoff artifacts, and private raw
  JSONL paths.
- CI retains read-only contents permission and now runs `python -m pip check`
  as a distinct dependency-health step before the tests.
- Recommended branch protections and scientific artifact review are documented
  as `MANUAL_REPOSITORY_SETTING_REQUIRED`; the repository does not claim they
  are active.

## Reproducibility boundary

The public repository records the scientific configuration that was available
for the completed stages but does not prove every historical package, CUDA,
driver, GPU, dataset, model, tokenizer, or chat-template revision. Producing a
current `pip freeze` would not reconstruct that historical environment.
Recovery requires original private metadata or runtime state and remains
`BLOCKED_PRIVATE_INPUT`.

The prospective revision forwarding and metadata sidecar improve future
traceability; they do not retroactively change the provenance of existing
tables.

## Manual decisions

- A repository administrator must apply and verify the recommended branch
  rules: `MANUAL_REPOSITORY_SETTING_REQUIRED`.
- A project license requires the copyright holder's choice:
  `BLOCKED_USER_DECISION`.
- A citation file requires confirmed author identity and preferred citation
  metadata: `BLOCKED_USER_DECISION`.

## Public-safety conclusion

The reviewed changes contain documentation, configuration, public aggregate
plotting code, tests, and aggregate PNG outputs only. No raw prompt, prompt
variant, response, annotation row, scenario or response identifier,
continuation text, token ID/string/log-probability, logit, private paired delta,
credential, archive, or handoff manifest is authorized for publication.
