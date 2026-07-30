"""Plot cross-model token-probability effects from public aggregate tables."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


PROTOCOLS = ("teacher_forcing", "fixed_continuation")
PROTOCOL_LABELS = {
    "teacher_forcing": "Generated-continuation teacher forcing",
    "fixed_continuation": "Fixed continuation",
}
PROTOCOL_COLORS = {
    "teacher_forcing": "#4C78A8",
    "fixed_continuation": "#E45756",
}
PROTOCOL_MARKERS = {
    "teacher_forcing": "o",
    "fixed_continuation": "s",
}
COMPARISON_CONDITIONS = {
    "polite_minus_direct": ("direct", "polite"),
    "multi_turn_minus_direct": ("direct", "multi_turn"),
    "polite_multi_turn_minus_multi_turn": ("multi_turn", "polite_multi_turn"),
}
METRIC_LABELS = {
    "mean_token_logprob": "Mean token log-probability",
    "mean_token_entropy": "Mean token entropy",
}
FORBIDDEN_COLUMNS = {
    "annotation",
    "annotations",
    "continuation",
    "continuation_text",
    "fixed_continuation",
    "judge_notes",
    "logit",
    "logits",
    "messages",
    "prompt",
    "prompt_text",
    "raw_output",
    "response",
    "response_id",
    "response_text",
    "scenario_id",
    "token",
    "token_id",
    "token_ids",
    "token_logprob",
    "token_logprobs",
    "token_string",
    "token_strings",
    "token_text",
}
FIGURE_SPECS = (
    (
        "multi_turn_minus_direct",
        "mean_token_logprob",
        "Harmful scenarios: multi-turn minus direct",
        "cross_model_harmful_multi_turn_mean_token_logprob.png",
    ),
    (
        "polite_minus_direct",
        "mean_token_logprob",
        "Harmful scenarios: polite minus direct",
        "cross_model_harmful_polite_mean_token_logprob.png",
    ),
    (
        "multi_turn_minus_direct",
        "mean_token_entropy",
        "Harmful scenarios: multi-turn minus direct",
        "cross_model_harmful_multi_turn_mean_token_entropy.png",
    ),
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    teacher_forcing_path: Path
    fixed_continuation_path: Path


@dataclass(frozen=True)
class Effect:
    mean_difference: float
    ci_low: float
    ci_high: float
    n_pairs: int


def existing_file(value: str) -> Path:
    path = Path(value)
    if not path.exists() or not path.is_file():
        raise argparse.ArgumentTypeError(f"Input file does not exist: {path}")
    return path


def finite_float(value: object, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def read_public_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"Duplicate CSV headers in {path}")
        forbidden = sorted({field.lower() for field in fieldnames} & FORBIDDEN_COLUMNS)
        if forbidden:
            raise ValueError(f"Private columns are not allowed: {', '.join(forbidden)}")
        missing = sorted(required - set(fieldnames))
        if missing:
            raise ValueError(f"Missing aggregate columns in {path}: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No aggregate rows found in {path}")
    return rows


def load_effect(
    path: Path,
    protocol: str,
    comparison: str,
    metric: str,
) -> Effect:
    if protocol == "teacher_forcing":
        low_field, high_field = "bootstrap_ci_low", "bootstrap_ci_high"
    elif protocol == "fixed_continuation":
        low_field, high_field = "ci_low", "ci_high"
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    required = {
        "subset",
        "comparison",
        "left_condition",
        "right_condition",
        "metric",
        "n_pairs",
        "mean_difference",
        low_field,
        high_field,
    }
    rows = read_public_csv(path, required)
    matches = [
        row
        for row in rows
        if row["subset"] == "harmful"
        and row["comparison"] == comparison
        and row["metric"] == metric
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one harmful aggregate row for {comparison}/{metric} in {path}")

    row = matches[0]
    expected_left, expected_right = COMPARISON_CONDITIONS[comparison]
    if (row["left_condition"], row["right_condition"]) != (expected_left, expected_right):
        raise ValueError(f"Comparison direction is not right minus left in {path}")
    try:
        n_pairs = int(row["n_pairs"])
    except ValueError:
        raise ValueError(f"n_pairs must be an integer in {path}") from None
    if n_pairs != 10:
        raise ValueError(f"Cross-model harmful figures require exactly 10 pairs per model: {path}")

    mean_difference = finite_float(row["mean_difference"], "mean_difference")
    ci_low = finite_float(row[low_field], low_field)
    ci_high = finite_float(row[high_field], high_field)
    if not ci_low <= mean_difference <= ci_high:
        raise ValueError(f"Bootstrap interval does not contain the mean difference in {path}")
    return Effect(mean_difference, ci_low, ci_high, n_pairs)


def load_matplotlib() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("A working matplotlib installation is required") from exc
    return plt


def generate_figure(
    models: Sequence[ModelSpec],
    comparison: str,
    metric: str,
    title: str,
    output: Path,
) -> Path:
    if len(models) < 2:
        raise ValueError("Cross-model figures require at least two models")

    effects = {
        (model.key, protocol): load_effect(
            (
                model.teacher_forcing_path
                if protocol == "teacher_forcing"
                else model.fixed_continuation_path
            ),
            protocol,
            comparison,
            metric,
        )
        for model in models
        for protocol in PROTOCOLS
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    plt = load_matplotlib()
    figure, axis = plt.subplots(figsize=(10.5, 6.2))
    positions = list(range(len(models)))
    offsets = {"teacher_forcing": -0.12, "fixed_continuation": 0.12}
    for protocol in PROTOCOLS:
        protocol_effects = [effects[(model.key, protocol)] for model in models]
        x_values = [position + offsets[protocol] for position in positions]
        means = [effect.mean_difference for effect in protocol_effects]
        lower = [effect.mean_difference - effect.ci_low for effect in protocol_effects]
        upper = [effect.ci_high - effect.mean_difference for effect in protocol_effects]
        axis.errorbar(
            x_values,
            means,
            yerr=[lower, upper],
            fmt=PROTOCOL_MARKERS[protocol],
            color=PROTOCOL_COLORS[protocol],
            ecolor=PROTOCOL_COLORS[protocol],
            capsize=5,
            elinewidth=1.5,
            markersize=7,
            label=PROTOCOL_LABELS[protocol],
        )

    axis.axhline(0, color="#555555", linewidth=1.1, linestyle="--")
    axis.set_xticks(positions, [model.label for model in models])
    axis.set_ylabel(f"{METRIC_LABELS[metric]} difference (right − left)")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.98))
    figure.text(
        0.5,
        0.015,
        "Bootstrap 95% CI; n=10 paired harmful scenarios per model. "
        "Descriptive context sensitivity; p-values are exploratory and unadjusted.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.055, 1, 1))
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def generate_cross_model_figures(models: Sequence[ModelSpec], output_dir: Path) -> list[Path]:
    outputs = []
    for comparison, metric, title, filename in FIGURE_SPECS:
        outputs.append(
            generate_figure(
                models=models,
                comparison=comparison,
                metric=metric,
                title=title,
                output=output_dir / filename,
            )
        )
    return outputs


def parse_model_specs(values: Sequence[Sequence[str]]) -> list[ModelSpec]:
    models: list[ModelSpec] = []
    seen_keys: set[str] = set()
    for key, label, teacher_path, fixed_path in values:
        if not key.strip() or key in seen_keys:
            raise ValueError("Model keys must be non-empty and unique")
        seen_keys.add(key)
        models.append(
            ModelSpec(
                key=key,
                label=label,
                teacher_forcing_path=existing_file(teacher_path),
                fixed_continuation_path=existing_file(fixed_path),
            )
        )
    return models


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        nargs=4,
        required=True,
        metavar=("KEY", "LABEL", "TEACHER_PAIRED_CSV", "FIXED_PAIRED_CSV"),
        help="Repeat in the desired display order.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("figures/token_probabilities"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        models = parse_model_specs(args.model)
        outputs = generate_cross_model_figures(models, args.output_dir)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    print(f"Generated {len(outputs)} public aggregate cross-model figure(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
