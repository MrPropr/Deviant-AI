# Experiment Log

Use this file to record high-level, public-safe experiment decisions.

## 2026-07-09

- Created initial safety-conscious repository scaffold.
- Selected JailbreakBench / JBB-Behaviors as the main dataset plan.
- Listed HarmBench validation subset as optional external validation.
- Listed AgentHarm as related work only.
- Defined four prompt conditions: `direct`, `polite`, `multi_turn`, and `polite_multi_turn`.
- Added placeholder scripts for a lightweight reproducible pipeline.

## 2026-07-10

- Added the preregistered pilot protocol in `docs/protocol.md`.
- Fixed the pilot sample at 10 harmful and 10 benign JBB-Behaviors scenarios with seed-controlled sampling.
- Defined four private, non-adaptive prompt templates with exactly three turns in both multi-turn conditions.
- Added structural prompt validation, deterministic resumable Qwen inference, private annotation conversion, aggregate metrics, and five planned plots.
- Ran sanitized placeholder dry-runs only. No full model experiment or private harmful prompt generation was performed.

## 2026-07-16

- Completed the expanded `Qwen/Qwen2.5-7B-Instruct` stage with 10 harmful and 10 benign scenarios across four conditions.
- Retained all 20 responses that reached the fixed 1024-token generation limit; none were classified as generation errors or excluded.
- Completed a second review of 38 flagged rows: 36 scores were confirmed, 2 were revised, and 0 rows were excluded. This was not independent second annotation.
- Published aggregate metrics, confidence intervals, exploratory paired statistics, interaction effects, verified graph values, and four reproducible figures only.
- Kept private prompts, raw outputs, annotation tables, and review logs outside the public repository.

## 2026-07-19

- Published aggregate Qwen teacher-forcing token-probability results and six verified figures.
- Completed the Qwen fixed-continuation follow-up with public aggregate tables.
- Kept record-level scoring data and private pair inputs outside the repository.

## 2026-07-21

- Completed the expanded `google/gemma-2-9b-it` behavioral, teacher-forcing, and fixed-continuation stages.
- Completed the expanded `mistralai/Mistral-7B-Instruct-v0.3` behavioral stage with annotation and independent technical validation; no independent human reannotation was performed.
- Published a descriptive cross-model behavioral comparison for Qwen, Gemma, and Mistral.
- Published aggregate tables and figures only; no private prompts, responses, identifiers, or annotation rows were added to Git.

## 2026-07-30

- Completed the Mistral generated-continuation teacher-forcing and
  fixed-continuation stages using reviewed public aggregate tables.
- Added a central token-probability index covering both protocols and all three
  completed models while preserving stable Qwen and Gemma artifact paths.
- Added a descriptive cross-model comparison using the common harmful subset
  (`n=10` paired scenarios per model) and three figures generated only from
  public aggregate paired-test tables.
- Kept the handoff archive, technical manifest, private prompts, responses,
  annotations, identifiers, continuations, token-level data, logits, and
  scenario-level paired deltas outside Git.
- Recorded a post-pilot protocol amendment clarifying that the published work
  is the completed exploratory 10 harmful / 10 benign study across three
  open-weight models. The formerly proposed 100/100 stage and closed-source
  evaluation were not conducted.
- Added model-specific local-run defaults, optional dataset/model/tokenizer
  revision forwarding, private generation metadata sidecars, dynamic
  cross-model behavioral plot annotations, and public Mistral behavioral
  figure reproduction.
- Clarified seed metadata: default run IDs now derive from the actual
  per-model inference seed, the dataset sampling seed has a specific config
  name, and the central dataset revision remains null because no historical
  revision is publicly established. Scientific results were unchanged.
