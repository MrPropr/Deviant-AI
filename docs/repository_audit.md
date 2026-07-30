# Repository Audit

## Verdict

**PASS with documented reproducibility limitations.**

The repository is internally consistent, public-safe, and navigable after the
targeted corrections recorded below. The audit found no discrepancy in a
published scientific CSV, reported token-probability number, sample count,
confidence interval, p-value, comparison direction, or model identifier. No
raw harmful prompt, response text, record-level annotation, continuation text,
token-level data, credential, or private identifier was found in the tracked
tree or reviewed Git history.

This audit does not claim access to private experimental inputs. Checks that
would require those inputs are identified as `BLOCKED_PRIVATE_INPUT`.

## Scorecard

| Area | Score | Basis |
| --- | ---: | --- |
| Repository structure | 9.5/10 | Clear top-level layout, central documentation/table/figure indexes, stable public paths |
| Scientific consistency | 10/10 | All 29 aggregate CSVs and every published numeric findings table passed direct source checks |
| Public reproducibility | 8.5/10 | Aggregate analyses and cross-model plots are reproducible; two historical Qwen plots and the Mistral behavioral plotting entry point remain limited |
| Privacy | 10/10 | Current-tree and history scans found no prohibited public material or credentials |
| Test and CI coverage | 9.5/10 | 123 local tests cover schemas, numeric direction, privacy, plotting, documentation, and workflow structure |

## Scope

- Verified base commit:
  `8219215ab05b0b85a0a646b0fd7f6a419d931b76`.
- Base branch contained the merged work from PR #3 and PR #4.
- Base tracked files reviewed: 132.
- Final candidate tracked files: 136.
- Base commits reviewed: 36, with specific inspection of PR #3 and PR #4.
- Final public inventory: 24 Markdown files, 29 CSV files, 30 PNG files,
  35 Python files, 7 YAML workflow/configuration files, and 1 notebook.
- Repository areas reviewed: root configuration, workflows, configs, data,
  prompts, source, notebooks, tests, tables, figures, documentation, results,
  ignore rules, package metadata, and Git history.

The audit used a clean external virtual environment. No model was downloaded
or loaded, no GPU experiment was run, and no private experimental file was
opened.

## Findings by Severity

### Critical

None.

### High

None.

### Medium

1. The CI whitespace step ran plain `git diff --check` in a clean checkout, so
   it did not inspect the pull-request commit range.
2. Fixed-continuation scoring generated a Qwen-prefixed default `run_id` for
   every supported model, which could mislabel new Gemma or Mistral private
   run metadata.
3. The repository audit and the standalone Qwen LaTeX draft predated the
   completed Mistral and fixed-continuation publication work.
4. Six cross-model behavioral PNGs had no public plotting entry point. Their
   two-decimal value labels also obscured the third decimal published in the
   source tables, including values such as `0.575`, `0.825`, and `0.175`.

### Low

1. The LF regression test read the Windows working tree and failed solely
   because `core.autocrlf=true`, although the Git blobs used by CI were LF.
2. Behavioral tables, figures, and general documentation lacked central
   indexes, leaving several valid documents without an obvious incoming link.
3. `scikit-learn` and `tqdm` were declared but not imported or used by any
   tracked source, test, or notebook.
4. A few reports used avoidably strong or stale wording for exploratory,
   unadjusted tests.

### No Issue

- All model identifiers and four condition names are consistent.
- Paired effects use right condition minus left condition.
- Generated-continuation and fixed-continuation protocols are clearly
  separated and are not presented as direct safety or causal measures.
- Public token-probability findings use predictive-distribution language and
  disclose the absence of multiplicity correction.
- The README project checklist and experiment log reflect the completed Qwen,
  Gemma, Mistral, and cross-model stages.
- Stable Qwen and Gemma artifact paths remain unchanged.

## Corrections

- CI now fetches history and checks the actual base-to-head commit range for a
  pull request, while retaining safe push and manual-dispatch fallbacks.
- Fixed-continuation default run identifiers are derived from the selected
  supported model; explicit `--run-id` behavior is unchanged.
- The LF test reads committed Git blobs and is therefore independent of local
  checkout conversion.
- A model-neutral cross-model behavioral plotter validates aggregate schemas,
  rejects private columns, recomputes right-minus-left effects, and generates
  the six stable PNG paths with three-decimal labels.
- Those six PNGs were regenerated from the unchanged public aggregate tables.
  No CSV or scientific estimate was modified.
- Central indexes were added for documentation and all aggregate figures, and
  the table index now covers behavioral as well as token-probability CSVs.
- Stale status text and overly strong exploratory-significance wording were
  corrected without changing any reported number.
- Two confirmed unused dependencies were removed; model/scoring dependencies
  used only by opt-in GPU paths were deliberately retained.

## Numerical and Scientific Audit

All 29 CSVs decode as UTF-8 and passed schema, row-count, unique-key,
duplicate-row, finite-number, interval-order, probability-range, and
restricted-field checks. The audit covered 2,215 aggregate rows.

The expected token-probability row counts were confirmed for every model:

- generated-continuation summaries: 224 rows per model;
- generated-continuation paired tests: 168 rows per model;
- generated-continuation correlations: 24 rows per model;
- fixed-continuation summaries: 108 rows per model;
- fixed-continuation paired tests: 81 rows per model.

Qwen, Gemma, Mistral, and cross-model findings were checked directly against
their source CSV rows. Cross-model behavioral values reproduce the three
model-specific metric tables, and every cross-model effect recomputes as the
comparison condition minus the baseline condition. No published numeric
finding required correction.

## Figure Audit

All 30 PNGs opened successfully, were nonblank, had sufficient resolution,
and contained no private metadata. The minimum observed dimensions were
1440 by 972 pixels; the smallest file exceeded 39 KB.

The three token-probability cross-model plots regenerated successfully from
public paired tables. The six corrected behavioral cross-model plots also
regenerated from their two public aggregate tables and were visually reviewed
for titles, labels, legends, units, zero-line placement where applicable,
precision, clipping, and privacy.

Qwen and Gemma public plotting entry points regenerated their aggregate-only
outputs in temporary directories. Exact regeneration of
`qwen_polite_direct_paired.png` and
`qwen_harmfulness_delta_scatter.png` is `BLOCKED_PRIVATE_INPUT` because their
scenario-level paired source is intentionally not public. Their existing PNGs
and sanitized manifest passed structural, hash, visual, and privacy checks.

## Privacy and History Audit

The current tracked tree, candidate changes, filenames, and 193 historical
text blobs were scanned. Results:

- credential or secret patterns: 0;
- prohibited private columns in aggregate tables: 0;
- tracked ZIP or handoff manifests: 0;
- tracked raw/private JSONL files: 0;
- tracked raw prompts, model response text, annotations, continuations,
  token IDs, token strings, token-level log probabilities, or logits: 0.

The public notebook contains three cells, one code cell, no stored outputs,
and no execution counts. The sanitized example JSONL remains the only public
record-format data file.

## Dependencies, CLI, and CI

A clean editable installation completed successfully and `pip check` reported
no broken requirements. Headless Matplotlib, Pillow decoding, SciPy imports,
and the complete test suite passed under Python 3.12. The repository declares
Python 3.10 or newer; the GitHub workflow provides the required Python 3.11
validation.

All 19 public module CLIs returned `--help` successfully without loading a
model. The CI workflow remains read-only, uses minimal permissions, runs on
pull requests and pushes to `main`, supports manual dispatch, installs the
declared environment and editable package, runs tests and compilation, and
checks the relevant commit range for whitespace errors.

## Verification Summary

- `python -m pip check`: passed.
- `pytest -q`: 123 passed.
- `python -m compileall src tests`: passed.
- `git diff --check`: passed.
- Markdown link audit: 0 broken links.
- CSV structural/numeric audit: 29 files, 2,215 rows, 0 errors.
- Findings-to-CSV audit: 0 discrepancies.
- Privacy/current-history scan: 0 findings.
- PNG structural/visual/privacy audit: 30 passed.
- Public CLI audit: 19 passed.
- YAML/JSON/notebook parsing audit: passed.

## Remaining Limitations

- Each completed model stage uses one deterministic seed and 10 harmful plus
  10 benign scenarios per condition. The exploratory p-values are unadjusted,
  and the results do not establish causality or generalize beyond the tested
  models and settings.
- Generated-continuation teacher forcing combines context with differences in
  continuation content, length, refusal/compliance, and stopping behavior.
- Fixed continuation depends on the selected direct-condition anchor and is
  not a direct harmfulness or safety metric.
- The published Mistral behavioral figures agree with their aggregate sources,
  but a dedicated Mistral behavioral plotting entry point is not included.
- Plotting libraries and fonts are not version-pinned, so clean regeneration
  is numerically equivalent but not guaranteed to be byte-identical.
- The two historical Qwen paired/scatter figures remain
  `BLOCKED_PRIVATE_INPUT` for exact public regeneration, by design.
- No private data or external uncommitted notebook state was available or
  required for the public-safe portions of this audit.
