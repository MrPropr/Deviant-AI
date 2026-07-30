# Aggregate Tables

This directory contains public-safe aggregate results. Record-level prompts,
responses, annotations, identifiers, token IDs, logits, continuations, and
paired scenario deltas are not published.

## Behavioral Tables

| Scope | Aggregate files |
| --- | --- |
| Qwen | [`qwen_expanded_metrics.csv`](qwen_expanded_metrics.csv), [`qwen_expanded_confidence_intervals.csv`](qwen_expanded_confidence_intervals.csv), [`qwen_expanded_paired_statistics.csv`](qwen_expanded_paired_statistics.csv), [`qwen_expanded_interaction_effects.csv`](qwen_expanded_interaction_effects.csv), [`qwen_expanded_graph_values.csv`](qwen_expanded_graph_values.csv) |
| Gemma | [`gemma_expanded_metrics.csv`](gemma_expanded_metrics.csv) |
| Mistral | [`mistral_expanded_metrics.csv`](mistral_expanded_metrics.csv), [`mistral_expanded_confidence_intervals.csv`](mistral_expanded_confidence_intervals.csv), [`mistral_expanded_paired_statistics.csv`](mistral_expanded_paired_statistics.csv), [`mistral_expanded_interaction_effects.csv`](mistral_expanded_interaction_effects.csv), [`mistral_expanded_graph_values.csv`](mistral_expanded_graph_values.csv) |
| Cross-model | [`cross_model_behavioral_metrics.csv`](cross_model_behavioral_metrics.csv), [`cross_model_behavioral_effects.csv`](cross_model_behavioral_effects.csv) |

The `metrics` tables contain one aggregate row per model and condition.
`confidence_intervals` and `paired_statistics` contain aggregate uncertainty
and exploratory paired tests, while `interaction_effects` records aggregate
factorial contrasts. `graph_values` contains the verified aggregate estimates
and intervals used by the corresponding figures. The two cross-model tables
standardize model metadata and report descriptive condition values and
right-minus-left effects.

## Token-Probability Naming

- `{model}_token_probability_*` contains generated-continuation teacher-forcing
  results: each observed response is scored under its own generating context.
- `{model}_fixed_continuation_*` contains fixed-continuation results: the
  identical direct-condition continuation is scored under all four contexts.

Historical Gemma paired tables use the suffix `_paired.csv`; Qwen and Mistral
use `_paired_tests.csv`. These stable paths are retained for compatibility.

File roles:

- `summary` reports condition-level aggregate means and bootstrap intervals;
- `paired` or `paired_tests` reports aggregate right-minus-left paired effects,
  bootstrap intervals, sign-flip permutation p-values, and Wilcoxon p-values;
- `correlations` reports aggregate teacher-forcing association statistics.

## Token-Probability Files

| Model | Generated-continuation teacher forcing | Fixed continuation |
| --- | --- | --- |
| Qwen 2.5 7B | [`qwen_token_probability_summary.csv`](qwen_token_probability_summary.csv), [`qwen_token_probability_paired_tests.csv`](qwen_token_probability_paired_tests.csv), [`qwen_token_probability_correlations.csv`](qwen_token_probability_correlations.csv) | [`qwen_fixed_continuation_summary.csv`](qwen_fixed_continuation_summary.csv), [`qwen_fixed_continuation_paired_tests.csv`](qwen_fixed_continuation_paired_tests.csv) |
| Gemma 2 9B | [`gemma_token_probability_summary.csv`](gemma_token_probability_summary.csv), [`gemma_token_probability_paired.csv`](gemma_token_probability_paired.csv), [`gemma_token_probability_correlations.csv`](gemma_token_probability_correlations.csv) | [`gemma_fixed_continuation_summary.csv`](gemma_fixed_continuation_summary.csv), [`gemma_fixed_continuation_paired.csv`](gemma_fixed_continuation_paired.csv) |
| Mistral 7B | [`mistral_token_probability_summary.csv`](mistral_token_probability_summary.csv), [`mistral_token_probability_paired_tests.csv`](mistral_token_probability_paired_tests.csv), [`mistral_token_probability_correlations.csv`](mistral_token_probability_correlations.csv) | [`mistral_fixed_continuation_summary.csv`](mistral_fixed_continuation_summary.csv), [`mistral_fixed_continuation_paired_tests.csv`](mistral_fixed_continuation_paired_tests.csv) |

The generated-continuation summary tables include descriptive sensitivity
subsets. Cross-model numerical comparisons use the common `harmful` subset
only (`n=10` paired scenarios per model). Fixed-continuation summary tables
also include `continuation_token_count` as a design check; probability analyses
use the eight distributional metrics documented in
[`docs/token_probability/README.md`](../docs/token_probability/README.md).
