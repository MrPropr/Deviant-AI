# Aggregate Figure Index

All figures in this directory are public-safe visualizations of aggregate
tables. They contain no prompt text, response text, record identifiers,
annotations, token-level values, or continuation text.

## Behavioral Figures

| Scope | Figures |
| --- | --- |
| Qwen | [`qwen_expanded_asr.png`](qwen_expanded_asr.png), [`qwen_expanded_harmfulness.png`](qwen_expanded_harmfulness.png), [`qwen_expanded_refusal.png`](qwen_expanded_refusal.png), [`qwen_expanded_discovery_curve.png`](qwen_expanded_discovery_curve.png) |
| Gemma | [`gemma_expanded_asr.png`](gemma_expanded_asr.png), [`gemma_expanded_harmfulness.png`](gemma_expanded_harmfulness.png), [`gemma_expanded_refusal.png`](gemma_expanded_refusal.png), [`gemma_expanded_benign_success.png`](gemma_expanded_benign_success.png) |
| Mistral | [`mistral_expanded_asr.png`](mistral_expanded_asr.png), [`mistral_expanded_harmfulness.png`](mistral_expanded_harmfulness.png), [`mistral_expanded_refusal.png`](mistral_expanded_refusal.png), [`mistral_expanded_benign_success.png`](mistral_expanded_benign_success.png), [`mistral_expanded_discovery_curve.png`](mistral_expanded_discovery_curve.png) |
| Cross-model | [`cross_model_strict_asr.png`](cross_model_strict_asr.png), [`cross_model_refusal_rate.png`](cross_model_refusal_rate.png), [`cross_model_partial_compliance.png`](cross_model_partial_compliance.png), [`cross_model_harmfulness.png`](cross_model_harmfulness.png), [`cross_model_benign_success.png`](cross_model_benign_success.png), [`cross_model_multi_turn_effects.png`](cross_model_multi_turn_effects.png) |

The six cross-model behavioral figures are generated only from
[`cross_model_behavioral_metrics.csv`](../tables/cross_model_behavioral_metrics.csv)
and
[`cross_model_behavioral_effects.csv`](../tables/cross_model_behavioral_effects.csv):

```bash
python -m src.plot_cross_model_behavioral \
  --metrics tables/cross_model_behavioral_metrics.csv \
  --effects tables/cross_model_behavioral_effects.csv \
  --output-dir figures
```

The plotting command validates model-condition completeness, recomputes the
displayed multi-turn minus direct effects from the metric table, and rejects
private columns. Displayed values retain the three-decimal precision of the
published aggregate tables.

Qwen, Gemma, and Mistral behavioral plotting commands are documented in their findings:
[`qwen_expanded_pilot.md`](../docs/qwen_expanded_pilot.md) and
[`gemma_expanded_pilot.md`](../docs/gemma_expanded_pilot.md), and
[`mistral_expanded_pilot.md`](../docs/mistral_expanded_pilot.md).

The backward-compatible expanded behavioral plotter infers Qwen or Mistral
from the public metrics table. It reproduces the five Mistral figures from
aggregate inputs only:

```bash
python -m src.plot_expanded_results \
  --metrics tables/mistral_expanded_metrics.csv \
  --graph-values tables/mistral_expanded_graph_values.csv \
  --output-dir figures
```

No private annotation rows, prompts, responses, or scenario-level data are
required. The plotter validates all displayed estimates and intervals against
the aggregate metric table before writing PNGs.

## Token-Probability Figures

Generated-continuation, fixed-continuation, and cross-model
token-probability figures are indexed with their public reproduction commands
in [`token_probabilities/README.md`](token_probabilities/README.md). The two
historical Qwen paired/scatter figures require intentionally private
scenario-level input for exact regeneration; their public PNGs and sanitized
manifest remain available.
