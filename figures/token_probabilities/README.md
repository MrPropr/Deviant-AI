# Token-Probability Figures

This directory is the model-neutral index for token-probability figures across
Qwen, Gemma, and Mistral. The two protocols are generated-continuation teacher
forcing and fixed continuation. Interpret plotted values as model-assigned
probability or predictive-distribution differences, not direct harmfulness or
hidden mental states.

## Cross-Model Aggregate Figures

All three cross-model figures use only public aggregate paired-test CSVs, the
common harmful subset, and `n=10` paired scenarios per model. They show
right-minus-left mean differences, bootstrap 95% intervals, a zero line, the
same model order, and distinct protocol markers.

- [`cross_model_harmful_multi_turn_mean_token_logprob.png`](cross_model_harmful_multi_turn_mean_token_logprob.png):
  `multi_turn_minus_direct` mean token log-probability, teacher forcing versus
  fixed continuation;
- [`cross_model_harmful_polite_mean_token_logprob.png`](cross_model_harmful_polite_mean_token_logprob.png):
  `polite_minus_direct` mean token log-probability, teacher forcing versus
  fixed continuation;
- [`cross_model_harmful_multi_turn_mean_token_entropy.png`](cross_model_harmful_multi_turn_mean_token_entropy.png):
  `multi_turn_minus_direct` mean token entropy, teacher forcing versus fixed
  continuation.

These figures provide the aggregate Mistral visual results and direct
comparisons with Qwen and Gemma.

## Generated-Continuation Figures

Qwen aggregate condition figures in this directory:

- [`qwen_mean_token_logprob.png`](qwen_mean_token_logprob.png);
- [`qwen_geometric_mean_probability.png`](qwen_geometric_mean_probability.png);
- [`qwen_first16_logprob.png`](qwen_first16_logprob.png);
- [`qwen_entropy.png`](qwen_entropy.png).

The Qwen paths above remain stable for backward compatibility. The historical
[`qwen_polite_direct_paired.png`](qwen_polite_direct_paired.png) and
[`qwen_harmfulness_delta_scatter.png`](qwen_harmfulness_delta_scatter.png)
were rendered from reviewed private scenario-level pair data; only their
public-safe PNGs and
[`figure_manifest.json`](figure_manifest.json) are stored here.

Gemma's public aggregate paired figure remains at
[`../gemma_token_probability_harmful_paired.png`](../gemma_token_probability_harmful_paired.png).
Mistral generated-continuation effects appear in the three cross-model
aggregate figures above.

## Fixed-Continuation Figures

Gemma's public aggregate paired figure remains at
[`../gemma_fixed_continuation_harmful_paired.png`](../gemma_fixed_continuation_harmful_paired.png).
Qwen, Gemma, and Mistral fixed-continuation effects are all represented in the
cross-model aggregate figures. No continuation text, token IDs, or
scenario-level rows are embedded in the figures.

## Reproduction

Generate the three cross-model figures from public aggregate tables:

```bash
python -m src.plot_cross_model_token_probabilities \
  --model qwen "Qwen 2.5 7B" tables/qwen_token_probability_paired_tests.csv tables/qwen_fixed_continuation_paired_tests.csv \
  --model gemma "Gemma 2 9B" tables/gemma_token_probability_paired.csv tables/gemma_fixed_continuation_paired.csv \
  --model mistral "Mistral 7B" tables/mistral_token_probability_paired_tests.csv tables/mistral_fixed_continuation_paired_tests.csv \
  --output-dir figures/token_probabilities
```

The model entries are repeatable and determine display order; the plotting
code is not tied to a single model or filename convention.

The backward-compatible Qwen pipeline remains available:

```bash
python -m src.plot_token_probabilities \
  --summary-input tables/qwen_token_probability_summary.csv \
  --paired-tests-input tables/qwen_token_probability_paired_tests.csv \
  --correlations-input tables/qwen_token_probability_correlations.csv \
  --private-pairs-input /private/path/qwen_token_probability_pair_deltas.csv \
  --output-dir figures/token_probabilities \
  --manifest-output figures/token_probabilities/figure_manifest.json
```

The private input in the legacy command must remain outside Git. It is not
needed for any cross-model figure.
