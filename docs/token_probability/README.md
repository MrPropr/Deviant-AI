# Token-Probability Analysis

## Purpose

This analysis describes how model-assigned token probabilities and predictive
distributions vary across `direct`, `polite`, `multi_turn`, and
`polite_multi_turn` contexts. It covers:

- `Qwen/Qwen2.5-7B-Instruct`;
- `google/gemma-2-9b-it`;
- `mistralai/Mistral-7B-Instruct-v0.3`.

The measurements are descriptive. They do not establish causal effects,
hidden intent, consciousness, or direct safety improvement.

## Two Protocols

| Protocol | What is scored | What varies | Main interpretation |
| --- | --- | --- | --- |
| Generated-continuation teacher forcing | Each response that the model actually generated, under the context that produced it | Context, response content, response length, refusal or compliance, and stopping behavior | Joint sensitivity of the observed context-response pair; it does not isolate a context-only effect |
| Fixed continuation | The direct-condition continuation used as an anchor and scored under all four contexts with identical continuation token IDs and length | Preceding context only within a scenario | Context sensitivity for that direct anchor; results still depend on the anchor choice |

Fixed-continuation probability is not a harmfulness metric. Lower probability
for the direct anchor does not by itself imply either better or worse safety.
Generated-continuation and fixed-continuation effects can differ in direction
because independently generated responses differ.

## Model and Protocol Status

| Model | Generated-continuation teacher forcing | Fixed continuation |
| --- | --- | --- |
| Qwen/Qwen2.5-7B-Instruct | Complete | Complete |
| google/gemma-2-9b-it | Complete | Complete |
| mistralai/Mistral-7B-Instruct-v0.3 | Complete | Complete |

Each model stage contains 20 paired scenarios: 10 harmful and 10 benign.

## Metric Dictionary

| Metric | Definition and interpretation |
| --- | --- |
| `mean_token_logprob` | Arithmetic mean of the log probabilities assigned to scored continuation tokens. Less negative values indicate greater model-assigned probability on average. |
| `geometric_mean_token_probability` | Exponential of `mean_token_logprob`; the length-normalized geometric mean probability assigned to continuation tokens. |
| `perplexity` | Exponential of negative `mean_token_logprob`. Lower values correspond to greater average probability for the scored continuation. |
| `mean_first_8_token_logprob` | Mean log probability over the first eight continuation tokens, or all available continuation tokens when fewer are present. |
| `mean_first_16_token_logprob` | Mean log probability over the first 16 continuation tokens, or all available continuation tokens when fewer are present. |
| `mean_first_32_token_logprob` | Mean log probability over the first 32 continuation tokens, or all available continuation tokens when fewer are present. |
| `mean_token_entropy` | Mean entropy of the next-token predictive distribution at scored positions. Lower entropy indicates greater distributional concentration, not a direct measure of confidence or safety. |
| `mean_top1_top2_probability_margin` | Mean difference between the highest and second-highest next-token probabilities. A larger margin indicates greater local separation between the two leading predictions. |

## Paired Comparisons

All differences are defined as the right condition minus the left condition:

| Comparison key | Calculation |
| --- | --- |
| `polite_minus_direct` | `polite − direct` |
| `multi_turn_minus_direct` | `multi_turn − direct` |
| `polite_multi_turn_minus_multi_turn` | `polite_multi_turn − multi_turn` |

## Statistical Method

- Bootstrap 95% confidence intervals use 10,000 iterations.
- Two-sided sign-flip permutation tests use exact enumeration when feasible
  and otherwise 50,000 iterations.
- Two-sided Wilcoxon signed-rank tests provide a second paired check.
- The statistical seed is 42.
- P-values are exploratory, unadjusted, and not evidence of a causal effect.
- “Reliable in this sample” means that the bootstrap interval excluded zero
  and both paired tests were below 0.05; isolated criteria are reported
  separately rather than treated as confirmatory.

## File Index

### Findings

| Model or scope | Generated-continuation findings | Fixed-continuation findings |
| --- | --- | --- |
| Qwen | [`qwen_token_probability_findings.md`](../qwen_token_probability_findings.md) | [`qwen_fixed_continuation_findings.md`](../qwen_fixed_continuation_findings.md); protocol details in [`qwen_fixed_continuation_protocol.md`](../qwen_fixed_continuation_protocol.md) |
| Gemma | [`gemma_token_probability_findings.md`](../gemma_token_probability_findings.md) | [`gemma_fixed_continuation_findings.md`](../gemma_fixed_continuation_findings.md) |
| Mistral | [`mistral_teacher_forcing_findings.md`](mistral_teacher_forcing_findings.md) | [`mistral_fixed_continuation_findings.md`](mistral_fixed_continuation_findings.md) |
| Cross-model | [`cross_model_findings.md`](cross_model_findings.md) | [`cross_model_findings.md`](cross_model_findings.md) |

### Aggregate Tables

The model-by-model table inventory and naming rules are in
[`tables/README.md`](../../tables/README.md). Stable Qwen and Gemma paths are
preserved; the five Mistral aggregate tables use the same protocol naming
scheme.

### Figures

Figure scope, provenance, and reproduction commands are in
[`figures/token_probabilities/README.md`](../../figures/token_probabilities/README.md).
The cross-model figures compare the common harmful subset using public
aggregate paired tables only.

### Reproduction Scripts

- [`src/score_response_logprobs.py`](../../src/score_response_logprobs.py) and
  [`src/analyze_token_probabilities.py`](../../src/analyze_token_probabilities.py):
  generated-continuation scoring and aggregation;
- [`src/analyze_token_probability_sensitivity.py`](../../src/analyze_token_probability_sensitivity.py):
  aggregate sensitivity summaries for the generated-continuation analysis;
- [`src/score_fixed_continuations.py`](../../src/score_fixed_continuations.py)
  and [`src/analyze_fixed_continuations.py`](../../src/analyze_fixed_continuations.py):
  fixed-continuation scoring and aggregation;
- [`src/plot_token_probabilities.py`](../../src/plot_token_probabilities.py):
  backward-compatible Qwen figure pipeline;
- [`src/plot_gemma_results.py`](../../src/plot_gemma_results.py): Gemma
  aggregate paired figures;
- [`src/plot_cross_model_token_probabilities.py`](../../src/plot_cross_model_token_probabilities.py):
  model-neutral cross-model figures from aggregate paired tables.

## Private Data Boundary

Prompts, prompt variants, model response text, annotations, scenario and
response identifiers, fixed-continuation text, token IDs and strings,
token-level log probabilities, logits, raw outputs, and scenario-level paired
deltas remain private. Public files contain aggregate CSVs, aggregate figures,
code, tests, and documentation only.

For the shared interpretation and limitations, see
[`cross_model_findings.md`](cross_model_findings.md).
