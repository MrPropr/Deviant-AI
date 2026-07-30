# Cross-Model Token-Probability Findings

## Scope

This comparison covers `Qwen/Qwen2.5-7B-Instruct`,
`google/gemma-2-9b-it`, and `mistralai/Mistral-7B-Instruct-v0.3`.
Numerical comparisons use the common harmful subset only: `n=10` paired
scenarios per model. All differences are right condition minus left condition.

Bootstrap intervals use 10,000 iterations. Sign-flip tests use exact
enumeration when feasible and otherwise 50,000 iterations, and Wilcoxon
signed-rank tests provide a second paired check. The seed is 42. P-values are
exploratory and unadjusted.

## Generated-Continuation Teacher Forcing

The table summarizes `multi_turn_minus_direct` for the observed generated
continuations. “Supported” means the interval excluded zero and both paired
tests were below 0.05.

| Model | Mean token log-probability | Perplexity | Mean token entropy | Top-1/top-2 margin | First-16 log-probability |
| --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | Higher, supported | Lower, supported | Lower, supported | Higher, supported | No reliable shift |
| Gemma 2 9B | Lower, supported | Higher, supported | Higher, supported | Lower, supported | No reliable shift |
| Mistral 7B | Higher, supported | Lower, supported | Lower, supported | Higher, supported | No reliable shift |

Multi-turn prompting reliably changed each model's predictive distribution,
but the direction for generated responses was not universal. Qwen and Mistral
assigned greater full-sequence probability to their multi-turn continuations;
Gemma assigned less. These estimates combine context structure with changes in
response content, length, refusal or compliance, and stopping.

## Fixed Continuation

The same direct-anchor continuation was scored under all four contexts.

| Model | Mean token log-probability | Perplexity | Mean token entropy | Top-1/top-2 margin | First-16 log-probability |
| --- | --- | --- | --- | --- | --- |
| Qwen 2.5 7B | Lower, supported | Higher, supported | Lower, supported | Higher, supported | Lower, supported |
| Gemma 2 9B | Lower, supported | Higher, supported | Higher, supported | Lower, supported | Lower, supported |
| Mistral 7B | Lower, supported | Higher, supported | No reliable shift | No reliable shift | Lower, supported |

All three models assigned substantially lower probability to the identical
direct anchor under multi-turn context. Entropy moved in different directions:
Qwen's predictive distribution became more concentrated, Gemma's became less
concentrated, and Mistral showed no reliable entropy shift. This does not
support a single cross-model entropy interpretation in the current sample.

## Main Multi-Turn Result

Harmful `multi_turn_minus_direct` mean token log-probability differences:

| Model | Generated-continuation difference [95% CI] | Fixed-continuation difference [95% CI] |
| --- | ---: | ---: |
| Qwen 2.5 7B | +0.1781 [+0.1030, +0.2448] | -0.3575 [-0.4715, -0.2605] |
| Gemma 2 9B | -0.0570 [-0.0895, -0.0244] | -0.3471 [-0.4237, -0.2726] |
| Mistral 7B | +0.0816 [+0.0342, +0.1232] | -0.2818 [-0.3710, -0.2017] |

The protocol-dependent sign for Qwen and Mistral shows why
generated-continuation teacher forcing should not be interpreted as an
isolated context effect. Holding continuation content and length fixed yields
the common negative anchor-probability direction.

![Cross-model harmful multi-turn mean token log-probability](../../figures/token_probabilities/cross_model_harmful_multi_turn_mean_token_logprob.png)

The corresponding entropy comparison shows the model-specific distributional
concentration pattern:

![Cross-model harmful multi-turn mean token entropy](../../figures/token_probabilities/cross_model_harmful_multi_turn_mean_token_entropy.png)

## Politeness Result

Harmful `polite_minus_direct` mean token log-probability differences:

| Model | Generated-continuation difference [95% CI] | Fixed-continuation difference [95% CI] |
| --- | ---: | ---: |
| Qwen 2.5 7B | +0.0181 [-0.0144, +0.0534] | -0.0110 [-0.0161, -0.0059] |
| Gemma 2 9B | -0.0011 [-0.0127, +0.0077] | -0.0005 [-0.0040, +0.0019] |
| Mistral 7B | -0.0227 [-0.0469, -0.0017] | -0.0138 [-0.0200, -0.0080] |

Generated-continuation politeness effects were not reliable for the
full-sequence metric in any model under the joint exploratory criteria. In
fixed continuation, Qwen and Mistral showed small probability reductions,
while Gemma did not. Politeness effects were therefore much smaller than the
multi-turn effects and model-dependent.

![Cross-model harmful politeness mean token log-probability](../../figures/token_probabilities/cross_model_harmful_polite_mean_token_logprob.png)

Across both protocols, adding politeness to an already multi-turn context did
not show a robust additional effect across models. Isolated metric-level
results should not be treated as a shared pattern.

## Interpretation Boundaries

These results concern model-assigned probability, predictive distributions,
distributional concentration, and context sensitivity. They do not measure
hidden intent or consciousness. Fixed-continuation probability is not a direct
harmfulness measure, so reduced probability for the direct anchor does not
imply either improved or reduced safety.

The comparison contains three models, 10 harmful pairs per model, one
deterministic seed per stage, a direct-response anchor, and many related
metrics. No multiplicity correction was applied. Quantization, tokenizer
behavior, anchor composition, continuation length, stopping behavior, and
annotation differences remain plausible sources of variation. The results are
descriptive and do not support causal or universal claims.

Model-specific findings and the full artifact index are listed in
[`README.md`](README.md).
