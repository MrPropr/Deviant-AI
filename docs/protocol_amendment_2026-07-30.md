# Protocol Amendment: Current Study Scope

Date: 2026-07-30

## Status

This document is a post-pilot scope clarification. It is not a
preregistration, was written after the pilot analyses, and does not modify any
recorded response, annotation, aggregate estimate, confidence interval,
p-value, sample size, seed, model identifier, or finding.

## Historical plan

The original protocol posed a broad question about open-weight and
closed-source-accessible language models. It also proposed a later main
experiment with 100 harmful and 100 benign scenarios per model.

That proposed 100/100 experiment was not conducted in the current repository
study. No closed-source model was evaluated, and closed-source systems are not
part of the reported conclusions.

## Completed study

The current publication reports a completed exploratory study with:

- 10 harmful and 10 benign paired scenarios;
- four conditions: `direct`, `polite`, `multi_turn`, and
  `polite_multi_turn`;
- three open-weight instruction-tuned models: Qwen 2.5 7B, Gemma 2 9B, and
  Mistral 7B v0.3;
- behavioral, generated-continuation teacher-forcing, and fixed-continuation
  aggregate analyses.

The current reported research question is:

> Across the three tested open-weight instruction-tuned models, how do polite
> and multi-turn prompt conditions differ from direct prompting in behavioral
> and token-probability measures?

All p-values remain exploratory and unadjusted. The study is not a
confirmatory 100/100 experiment, and its descriptive associations support no
causal or universal claims.

## Future work

A 100 harmful / 100 benign experiment is optional future work. If undertaken,
it should have a new prospective protocol, explicit revision pins, an
environment record, and a prespecified multiplicity strategy. It must not be
described as a completed stage of the current study.
