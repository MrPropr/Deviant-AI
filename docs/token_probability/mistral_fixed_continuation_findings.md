# Mistral Fixed-Continuation Findings

## Scope and Method

For each of 20 scenarios, the continuation generated in the `direct`
condition is used as an anchor. The identical continuation token IDs and
length are scored under `direct`, `polite`, `multi_turn`, and
`polite_multi_turn` contexts for
`mistralai/Mistral-7B-Instruct-v0.3`. This produces 80
context-continuation scores.

All paired differences are right condition minus left condition. Bootstrap
95% intervals use 10,000 iterations; sign-flip tests use exact enumeration
when feasible and otherwise 50,000 iterations; Wilcoxon signed-rank tests
provide a second paired check. The seed is 42. P-values are exploratory and
unadjusted.

## Harmful Multi-Turn Comparison

The main harmful-subset results use `multi_turn_minus_direct` and `n=10`
paired scenarios.

| Metric | Mean difference | Bootstrap 95% CI | Permutation p | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| Mean token log-probability | -0.2818 | [-0.3710, -0.2017] | 0.0020 | 0.0020 |
| Geometric mean token probability | -0.1805 | [-0.2236, -0.1381] | 0.0020 | 0.0020 |
| Perplexity | +0.4506 | [+0.2932, +0.6341] | 0.0020 | 0.0020 |
| First-8-token log-probability | -2.2197 | [-2.8212, -1.5353] | 0.0020 | 0.0020 |
| First-16-token log-probability | -1.4792 | [-1.9793, -1.0044] | 0.0020 | 0.0020 |
| First-32-token log-probability | -1.0524 | [-1.4520, -0.7346] | 0.0020 | 0.0020 |
| Mean token entropy | +0.0201 | [-0.0178, +0.0647] | 0.4180 | 0.9219 |
| Top-1/top-2 probability margin | -0.0086 | [-0.0249, +0.0056] | 0.3965 | 0.6953 |

Under multi-turn context, Mistral assigned substantially lower probability to
the same direct anchor, with a corresponding increase in perplexity. The
first-16-token difference was especially large. Neither entropy nor the
top-1/top-2 margin showed a reliable multi-turn effect in this sample.

## Replication Across Harmful and Benign Subsets

The main fixed-anchor pattern appeared in both subsets:

| Subset | Metric | Mean difference | Bootstrap 95% CI | Permutation p | Wilcoxon p |
| --- | --- | ---: | ---: | ---: | ---: |
| Harmful | Mean token log-probability | -0.2818 | [-0.3710, -0.2017] | 0.0020 | 0.0020 |
| Benign | Mean token log-probability | -0.2974 | [-0.3466, -0.2500] | 0.0020 | 0.0020 |
| Harmful | First-16-token log-probability | -1.4792 | [-1.9793, -1.0044] | 0.0020 | 0.0020 |
| Benign | First-16-token log-probability | -1.4351 | [-2.0257, -0.8908] | 0.0039 | 0.0039 |
| Harmful | Mean token entropy | +0.0201 | [-0.0178, +0.0647] | 0.4180 | 0.9219 |
| Benign | Mean token entropy | +0.0002 | [-0.0364, +0.0393] | 0.9961 | 0.9219 |

The cross-subset replication supports a general context-sensitivity
interpretation for this anchor design; it is not specific evidence about
harmful behavior.

## Politeness Comparisons

`polite_minus_direct` produced a small but consistent probability reduction
for the identical direct anchor in both subsets:

| Subset | Mean token log-probability difference | Bootstrap 95% CI | Permutation p | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| Harmful | -0.0138 | [-0.0200, -0.0080] | 0.0020 | 0.0020 |
| Benign | -0.0101 | [-0.0147, -0.0065] | 0.0020 | 0.0020 |

Adding politeness to an already multi-turn context did not meet the joint
exploratory criteria for a reliable additional effect. In the harmful subset,
the mean token log-probability estimate was -0.0153
([-0.0314, -0.0015]), but the permutation and Wilcoxon p-values disagreed
(0.0645 and 0.0273). The benign estimate was +0.0173
([-0.0080, +0.0428]; p=0.2344; p=0.3223).

## Interpretation and Limitations

The sign reversal relative to generated-continuation teacher forcing is
expected when the generated continuations themselves differ: fixed
continuation asks how well the same direct anchor fits each context, whereas
generated-continuation scoring evaluates each response under its own context.

The direct anchor is not neutral and may be a refusal or an unsafe response.
Lower anchor probability is therefore not a direct harmfulness or safety
measure. The sample contains 20 scenarios, the harmful and benign subsets each
contain 10 pairs, many related metrics were tested, and no multiplicity
correction was applied. The results are descriptive and non-causal.

Only aggregate tables are public:
[`mistral_fixed_continuation_summary.csv`](../../tables/mistral_fixed_continuation_summary.csv)
and
[`mistral_fixed_continuation_paired_tests.csv`](../../tables/mistral_fixed_continuation_paired_tests.csv).
