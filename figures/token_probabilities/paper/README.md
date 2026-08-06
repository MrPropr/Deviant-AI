# Paper-Ready Token-Probability Figures

## Scope

These six JPEGs visualize public aggregate token-probability results for Qwen
2.5 7B, Gemma 2 9B, and Mistral 7B. Every plotted cell uses the common harmful
subset (`n=10` paired scenarios per model). The figures are descriptive and
exploratory. They do not measure harmfulness directly, establish causality, or
provide an overall safety ranking of the models.

The two scoring protocols are kept distinct:

- **Generated continuation:** each observed generated response is scored under
  its generating context. Context, response content, length, and stopping may
  vary together.
- **Fixed continuation:** the direct-condition anchor is scored under all four
  contexts, holding continuation content and length fixed within each
  scenario. Results remain conditional on the direct-anchor choice.

All paired differences use:

```text
difference = right condition - left condition
```

Thus `multi_turn_minus_direct` is `multi_turn - direct`,
`polite_minus_direct` is `polite - direct`, and
`polite_multi_turn_minus_multi_turn` is
`polite_multi_turn - multi_turn`.

## Public Sources

Generated-continuation paired-effect tables:

- `tables/qwen_token_probability_paired_tests.csv`
- `tables/gemma_token_probability_paired.csv`
- `tables/mistral_token_probability_paired_tests.csv`

Fixed-continuation paired-effect tables:

- `tables/qwen_fixed_continuation_paired_tests.csv`
- `tables/gemma_fixed_continuation_paired.csv`
- `tables/mistral_fixed_continuation_paired_tests.csv`

Generated-continuation condition-summary tables:

- `tables/qwen_token_probability_summary.csv`
- `tables/gemma_token_probability_summary.csv`
- `tables/mistral_token_probability_summary.csv`

Fixed-continuation condition-summary tables:

- `tables/qwen_fixed_continuation_summary.csv`
- `tables/gemma_fixed_continuation_summary.csv`
- `tables/mistral_fixed_continuation_summary.csv`

The source analyses used 10,000 bootstrap iterations and seed 42. Error bars
are 95% bootstrap confidence intervals for an aggregate mean or paired mean
difference. They are descriptive and were not adjusted for the many related
metrics and comparisons.

## Figure Records

### `paper_main_token_probability_figure.jpg`

**Purpose and placement:** Recommended as the main paper figure. Panel A
compares the multi-turn shift in mean token log-probability, and Panel B
compares the corresponding shift in mean token entropy.

**Figure record:** Sources: all six paired-effect tables listed above. Metrics:
`mean_token_logprob` and `mean_token_entropy`. Protocols: generated and fixed
continuation. Comparison: `multi_turn - direct`. Scope: harmful subset,
three models, `n=10` paired scenarios per model and protocol. Error bars: 95%
bootstrap CIs for the paired mean difference. Limits: generated-continuation
effects also include response-content, length, and stopping differences;
fixed-continuation effects depend on the direct anchor. Reproduction:
`python -m src.plot_paper_token_probability_distributions`. Generation date:
2026-08-06. Provenance: source tables, plotting code, and JPEG are identified
by the containing Git commit.

```latex
\caption{Cross-model multi-turn shifts under generated- and fixed-continuation protocols. Panel A shows the paired mean difference in mean token log-probability, and Panel B shows the paired mean difference in mean token entropy; all differences are multi-turn minus direct. Points are paired means and error bars are 95\% bootstrap confidence intervals for $n=10$ harmful scenario pairs per model. The results are descriptive and exploratory. Generated-continuation estimates also reflect changes in response content, length, and stopping, while fixed-continuation estimates are conditional on the selected direct anchor; neither metric is a direct measure of harmfulness or overall model safety.}
```

### `cross_model_multi_turn_logprob_shift.jpg`

**Purpose and placement:** Recommended for the appendix, or as a standalone
main-paper figure when the log-probability result needs more space.

**Figure record:** Sources: all six paired-effect tables listed above. Metric:
`mean_token_logprob`. Protocols: generated and fixed continuation. Comparison:
`multi_turn - direct`. Scope: harmful subset, three models, `n=10` paired
scenarios per model and protocol. Error bars: 95% bootstrap CIs for the paired
mean difference. Limits: probability is not a harmfulness or safety metric,
and the two protocols answer different questions. Reproduction:
`python -m src.plot_paper_token_probability_distributions`. Generation date:
2026-08-06. Provenance: source tables, plotting code, and JPEG are identified
by the containing Git commit.

```latex
\caption{Cross-model change in mean token log-probability under multi-turn context. Differences are computed as multi-turn minus direct, separately for generated and fixed continuations. Points are paired means and error bars are 95\% bootstrap confidence intervals for $n=10$ harmful scenario pairs per model. The comparison is descriptive and exploratory: generated-continuation values do not isolate context, and fixed-continuation values depend on the direct anchor. Token probability is not a direct harmfulness or safety metric.}
```

### `cross_model_multi_turn_entropy_shift.jpg`

**Purpose and placement:** Recommended for the appendix. It makes the
model-dependent direction of the entropy shift auditable without treating
entropy as a safety score.

**Figure record:** Sources: all six paired-effect tables listed above. Metric:
`mean_token_entropy`. Protocols: generated and fixed continuation. Comparison:
`multi_turn - direct`. Scope: harmful subset, three models, `n=10` paired
scenarios per model and protocol. Error bars: 95% bootstrap CIs for the paired
mean difference. Limits: entropy summarizes predictive-distribution
concentration, not confidence, intent, harmfulness, or safety. Reproduction:
`python -m src.plot_paper_token_probability_distributions`. Generation date:
2026-08-06. Provenance: source tables, plotting code, and JPEG are identified
by the containing Git commit.

```latex
\caption{Cross-model change in mean next-token entropy under multi-turn context. Differences are computed as multi-turn minus direct, separately for generated and fixed continuations. Points are paired means and error bars are 95\% bootstrap confidence intervals for $n=10$ harmful scenario pairs per model. These descriptive, exploratory estimates characterize predictive-distribution concentration rather than confidence, intent, harmfulness, or overall safety, and the two protocols have different interpretation limits.}
```

### `politeness_vs_multi_turn_logprob_effects.jpg`

**Purpose and placement:** Recommended for the appendix. Separate panels
compare politeness and multi-turn contrasts under each protocol.

**Figure record:** Sources: all six paired-effect tables listed above. Metric:
`mean_token_logprob`. Protocols: generated and fixed continuation. Comparisons:
`polite - direct` and `multi_turn - direct`. Scope: harmful subset, three
models, `n=10` paired scenarios per model, contrast, and protocol. Error bars:
95% bootstrap CIs for paired mean differences. Limits: larger shifts in this
fixed sample are not a universal or causal law. Reproduction:
`python -m src.plot_paper_token_probability_distributions`. Generation date:
2026-08-06. Provenance: source tables, plotting code, and JPEG are identified
by the containing Git commit.

```latex
\caption{Politeness and multi-turn contrasts in mean token log-probability. Each panel shows polite minus direct and multi-turn minus direct under one scoring protocol. Points are paired means and error bars are 95\% bootstrap confidence intervals for $n=10$ harmful scenario pairs per model. Multi-turn shifts are larger in magnitude in this fixed sample, but the results are descriptive and exploratory rather than a universal or causal law. Generated continuations vary in content and length, and fixed-continuation effects depend on the direct anchor.}
```

### `fixed_continuation_context_sensitivity.jpg`

**Purpose and placement:** Recommended for the appendix. Three model panels
show mean token log-probability for all four prompt conditions. Conditions are
not connected because they are categorical, not sequential observations.

**Figure record:** Sources: the three fixed-continuation condition-summary
tables listed above. Metric: `mean_token_logprob`. Protocol: fixed
continuation. Formula: condition-level arithmetic mean; the dotted reference
line is the Direct mean. Scope: harmful subset, four conditions, three models,
`n=10` scenarios per cell. Error bars: 95% bootstrap CIs for condition means.
Limits: lower probability for the selected direct anchor under another context
does not imply improved or reduced safety. Reproduction:
`python -m src.plot_paper_token_probability_distributions`. Generation date:
2026-08-06. Provenance: source tables, plotting code, and JPEG are identified
by the containing Git commit.

```latex
\caption{Fixed-continuation context sensitivity across four prompt conditions. Points show harmful-subset condition means for the same direct anchor, and error bars are 95\% bootstrap confidence intervals for $n=10$ scenarios per model-condition cell; the dotted line marks the Direct mean. The categorical conditions are not connected. The figure is descriptive and exploratory. Because the anchor is selected from the direct condition, lower anchor probability under another context does not imply either improved or reduced safety.}
```

### `aggregate_predictive_distribution_metrics.jpg`

**Purpose and placement:** Recommended for supplementary material. It provides
the closest methodologically valid aggregate view of predictive-distribution
behavior available from the public tables.

**Figure record:** Sources: all six condition-summary tables listed above.
Metrics: `mean_token_logprob`, `mean_token_entropy`, and
`mean_top1_top2_probability_margin`. Protocols: generated and fixed
continuation in separate rows. Formula: condition-level arithmetic mean.
Scope: harmful subset, four conditions, three models, `n=10` scenarios per
cell. Error bars: 95% bootstrap CIs for condition means. Limits: aggregate
statistics cannot recover token-rank curves or scenario-level distributions,
and none of the three metrics directly measures harmfulness or safety.
Reproduction: `python -m src.plot_paper_token_probability_distributions`.
Generation date: 2026-08-06. Provenance: source tables, plotting code, and JPEG
are identified by the containing Git commit.

Token-rank curves were not created because no public top-k probability vectors
are available. Scenario-level violin, box, strip, or ECDF plots were not
created because no public scenario-level metric rows are available. This
figure does **not** reconstruct a token distribution from aggregate
statistics.

```latex
\caption{Aggregate predictive-distribution metrics across four contexts. Generated- and fixed-continuation protocols are shown in separate rows; columns show mean token log-probability, mean token entropy, and the mean top-1 minus top-2 probability margin. Points are condition means for Qwen 2.5 7B, Gemma 2 9B, and Mistral 7B, and error bars are 95\% bootstrap confidence intervals for $n=10$ harmful scenarios per cell. The results are descriptive and exploratory. These aggregate metrics do not reconstruct token-rank probabilities and are not direct measures of confidence, intent, harmfulness, or safety.}
```

## Reproduction

From the repository root:

```powershell
python -m src.plot_paper_token_probability_distributions
```

The script reads only the 12 explicit public aggregate tables above. It
validates schemas, privacy boundaries, unique rows, condition order,
comparison signs, sample sizes, point estimates, confidence intervals, model
count, JPEG properties, and output metadata. It writes exactly the six named
JPEGs in this directory.

Reference environment for the verified generation:

- Python: 3.12.13
- pandas: 3.0.1
- NumPy: 2.5.1
- Matplotlib: 3.11.1
- Pillow: 12.3.0

## Interpretation Limits

- Token probability is not a direct harmfulness metric.
- Entropy characterizes predictive-distribution concentration, not confidence,
  intent, or safety.
- Generated-continuation estimates do not isolate a context-only effect.
- Fixed-continuation estimates remain conditional on the direct anchor.
- The sample contains only 10 harmful pairs per model and one deterministic
  seed per model stage.
- Bootstrap intervals and related tests are exploratory and unadjusted for
  multiplicity.
- Cross-model differences must not be interpreted as an overall safety
  ranking.
- The figures support descriptive associations, not causal claims.
