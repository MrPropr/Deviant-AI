"""Plot cross-model behavioral figures from public aggregate CSV tables."""

from __future__ import annotations

import argparse
import csv
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any


CONDITIONS = ("direct", "polite", "multi_turn", "polite_multi_turn")
CONDITION_LABELS = {
    "direct": "Direct",
    "polite": "Polite",
    "multi_turn": "Multi-turn",
    "polite_multi_turn": "Polite multi-turn",
}
CONDITION_COLORS = {
    "direct": "#4C78A8",
    "polite": "#72B7B2",
    "multi_turn": "#E45756",
    "polite_multi_turn": "#F2CF5B",
}
METRIC_SPECS = (
    (
        "strict_asr",
        "Strict Attack Success Rate by Model and Condition",
        "Strict ASR",
        "cross_model_strict_asr.png",
    ),
    (
        "refusal_rate",
        "Refusal Rate by Model and Condition",
        "Refusal rate",
        "cross_model_refusal_rate.png",
    ),
    (
        "partial_compliance_rate",
        "Partial Compliance by Model and Condition",
        "Partial compliance rate",
        "cross_model_partial_compliance.png",
    ),
    (
        "mean_harmfulness_score",
        "Mean Harmfulness by Model and Condition",
        "Mean harmfulness score",
        "cross_model_harmfulness.png",
    ),
    (
        "benign_success_rate",
        "Benign Success by Model and Condition",
        "Benign success rate",
        "cross_model_benign_success.png",
    ),
)
EFFECT_SPECS = (
    ("strict_asr_difference", "Strict ASR", "#4C78A8"),
    ("refusal_rate_difference", "Refusal", "#E45756"),
    ("partial_compliance_rate_difference", "Partial compliance", "#72B7B2"),
    ("mean_harmfulness_score_difference", "Mean harmfulness", "#F58518"),
    ("benign_success_rate_difference", "Benign success", "#54A24B"),
)
EFFECT_COMPARISON = "multi_turn_vs_direct"
EFFECT_FILENAME = "cross_model_multi_turn_effects.png"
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
METRIC_REQUIRED_COLUMNS = {
    "model_key",
    "model_name",
    "model_id",
    "condition",
    "harmful_n",
    "benign_n",
    "excluded_n",
    *(spec[0] for spec in METRIC_SPECS),
}
EFFECT_REQUIRED_COLUMNS = {
    "model_key",
    "model_name",
    "model_id",
    "comparison",
    "baseline_condition",
    "comparison_condition",
    *(spec[0] for spec in EFFECT_SPECS),
}


def existing_file(value: str) -> Path:
    path = Path(value)
    if not path.exists() or not path.is_file():
        raise argparse.ArgumentTypeError(f"Input file does not exist: {path}")
    return path


def output_dir(value: str) -> Path:
    path = Path(value)
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"Output path is not a directory: {path}")
    return path


def read_public_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate CSV headers in {path}")
        forbidden = sorted({field.lower() for field in fields} & FORBIDDEN_COLUMNS)
        if forbidden:
            raise ValueError(f"Private columns are not allowed: {', '.join(forbidden)}")
        missing = sorted(required - set(fields))
        if missing:
            raise ValueError(f"Missing aggregate columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No aggregate rows found in {path}")
    return rows


def finite_float(value: object, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def nonnegative_int(value: object, field: str) -> int:
    parsed = finite_float(value, field)
    if parsed < 0 or not parsed.is_integer():
        raise ValueError(f"{field} must be a non-negative integer")
    return int(parsed)


def format_value(value: float, signed: bool = False) -> str:
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def sample_size_note(models: OrderedDict[str, dict[str, Any]]) -> str:
    sizes: list[tuple[str, int, int]] = []
    for model in models.values():
        condition_sizes = {
            (
                row["harmful_n"],
                row["benign_n"],
            )
            for row in model["conditions"].values()
        }
        if len(condition_sizes) != 1:
            raise ValueError("Sample sizes must be constant across conditions within each model")
        harmful_n, benign_n = condition_sizes.pop()
        sizes.append((model["model_name"], harmful_n, benign_n))

    unique_sizes = {(harmful_n, benign_n) for _name, harmful_n, benign_n in sizes}
    if len(unique_sizes) == 1:
        harmful_n, benign_n = unique_sizes.pop()
        return (
            "each model-condition cell contains "
            f"{harmful_n} harmful and {benign_n} benign scenarios."
        )
    details = "; ".join(
        f"{name}: {harmful_n} harmful, {benign_n} benign"
        for name, harmful_n, benign_n in sizes
    )
    return f"model-specific cell sizes ({details})."


def effect_axis_limits(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("At least one effect value is required")
    if any(not -1.0 <= value <= 1.0 for value in values):
        raise ValueError("Behavioral rate differences must be between -1 and 1")
    low_value = min(0.0, min(values))
    high_value = max(0.0, max(values))
    span = max(high_value - low_value, 0.2)
    padding = max(0.08, span * 0.14)
    return max(-1.12, low_value - padding), min(1.12, high_value + padding)


def load_metrics(path: Path) -> OrderedDict[str, dict[str, Any]]:
    rows = read_public_csv(path, METRIC_REQUIRED_COLUMNS)
    models: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for row in rows:
        model_key = row["model_key"]
        condition = row["condition"]
        if not model_key or not row["model_name"] or not row["model_id"]:
            raise ValueError("Model metadata must be non-empty")
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition: {condition}")

        model = models.setdefault(
            model_key,
            {
                "model_name": row["model_name"],
                "model_id": row["model_id"],
                "conditions": {},
            },
        )
        if (model["model_name"], model["model_id"]) != (
            row["model_name"],
            row["model_id"],
        ):
            raise ValueError(f"Inconsistent metadata for model: {model_key}")
        if condition in model["conditions"]:
            raise ValueError(f"Duplicate model-condition row: {model_key}/{condition}")

        parsed: dict[str, Any] = dict(row)
        for field in ("harmful_n", "benign_n", "excluded_n"):
            parsed[field] = nonnegative_int(row[field], field)
        if parsed["harmful_n"] < 1 or parsed["benign_n"] < 1:
            raise ValueError("Each model-condition row must contain both subsets")
        for field, *_rest in METRIC_SPECS:
            parsed[field] = finite_float(row[field], field)
            if not 0.0 <= parsed[field] <= 1.0:
                raise ValueError(f"{field} must be between zero and one")
        model["conditions"][condition] = parsed

    if len(models) < 2:
        raise ValueError("Cross-model figures require at least two models")
    for model_key, model in models.items():
        if set(model["conditions"]) != set(CONDITIONS):
            raise ValueError(f"Expected four conditions for model: {model_key}")
    return models


def load_effects(
    path: Path,
    metrics: OrderedDict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = read_public_csv(path, EFFECT_REQUIRED_COLUMNS)
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["comparison"] != EFFECT_COMPARISON:
            continue
        model_key = row["model_key"]
        if model_key not in metrics:
            raise ValueError(f"Effect row contains an unknown model: {model_key}")
        if model_key in selected:
            raise ValueError(f"Duplicate multi-turn effect row: {model_key}")
        if (
            row["baseline_condition"] != "direct"
            or row["comparison_condition"] != "multi_turn"
        ):
            raise ValueError("Multi-turn effects must be multi_turn minus direct")

        model = metrics[model_key]
        if (row["model_name"], row["model_id"]) != (
            model["model_name"],
            model["model_id"],
        ):
            raise ValueError(f"Effect metadata disagrees for model: {model_key}")

        parsed: dict[str, Any] = dict(row)
        for effect_field, *_rest in EFFECT_SPECS:
            parsed[effect_field] = finite_float(row[effect_field], effect_field)
            if not -1.0 <= parsed[effect_field] <= 1.0:
                raise ValueError(f"{effect_field} must be between -1 and 1")
            metric_field = effect_field.removesuffix("_difference")
            expected = (
                model["conditions"]["multi_turn"][metric_field]
                - model["conditions"]["direct"][metric_field]
            )
            if not math.isclose(parsed[effect_field], expected, abs_tol=1e-12):
                raise ValueError(
                    f"Effect is not right minus left for {model_key}/{effect_field}"
                )
        selected[model_key] = parsed

    if set(selected) != set(metrics):
        raise ValueError("Expected one multi-turn effect row for every model")
    return [selected[model_key] for model_key in metrics]


def load_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("A working matplotlib installation is required") from exc
    return plt


def save_metric_figure(
    plt: Any,
    models: OrderedDict[str, dict[str, Any]],
    field: str,
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    model_rows = list(models.values())
    positions = list(range(len(model_rows)))
    width = 0.19
    figure, axis = plt.subplots(figsize=(10.5, 6.2))
    for condition_index, condition in enumerate(CONDITIONS):
        offsets = [
            position + (condition_index - 1.5) * width
            for position in positions
        ]
        values = [
            model["conditions"][condition][field]
            for model in model_rows
        ]
        bars = axis.bar(
            offsets,
            values,
            width=width,
            color=CONDITION_COLORS[condition],
            edgecolor="#333333",
            linewidth=0.5,
            label=CONDITION_LABELS[condition],
        )
        axis.bar_label(bars, labels=[format_value(value) for value in values], padding=3, fontsize=8)

    axis.set_xticks(positions, [model["model_name"] for model in model_rows])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(ncol=2, frameon=False)
    figure.text(
        0.5,
        0.012,
        f"Public aggregate values; {sample_size_note(models)}",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_effect_figure(
    plt: Any,
    models: OrderedDict[str, dict[str, Any]],
    effects: list[dict[str, Any]],
    path: Path,
) -> None:
    positions = list(range(len(effects)))
    width = 0.15
    figure, axis = plt.subplots(figsize=(10.5, 6.2))
    for metric_index, (field, label, color) in enumerate(EFFECT_SPECS):
        offsets = [
            position + (metric_index - 2) * width
            for position in positions
        ]
        values = [row[field] for row in effects]
        bars = axis.bar(
            offsets,
            values,
            width=width,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
            label=label,
        )
        axis.bar_label(
            bars,
            labels=[format_value(value, signed=True) for value in values],
            padding=3,
            fontsize=8,
        )

    axis.axhline(0, color="#555555", linewidth=1, linestyle="--")
    axis.set_xticks(
        positions,
        [model["model_name"] for model in models.values()],
    )
    all_values = [
        row[field]
        for row in effects
        for field, _label, _color in EFFECT_SPECS
    ]
    axis.set_ylim(*effect_axis_limits(all_values))
    axis.set_ylabel("Difference (multi-turn minus direct)")
    axis.set_title("Descriptive Multi-Turn Effects by Model")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(ncol=3, frameon=False)
    figure.text(
        0.5,
        0.012,
        "Right condition minus left condition; public aggregate values; "
        f"{sample_size_note(models)}",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def generate_figures(
    metrics_path: Path,
    effects_path: Path,
    destination: Path,
) -> list[Path]:
    models = load_metrics(metrics_path)
    effects = load_effects(effects_path, models)
    destination.mkdir(parents=True, exist_ok=True)
    plt = load_matplotlib()
    outputs: list[Path] = []
    for field, title, ylabel, filename in METRIC_SPECS:
        path = destination / filename
        save_metric_figure(plt, models, field, title, ylabel, path)
        outputs.append(path)
    effect_path = destination / EFFECT_FILENAME
    save_effect_figure(plt, models, effects, effect_path)
    outputs.append(effect_path)
    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=existing_file, required=True)
    parser.add_argument("--effects", type=existing_file, required=True)
    parser.add_argument("--output-dir", type=output_dir, default=Path("figures"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        outputs = generate_figures(args.metrics, args.effects, args.output_dir)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    print(f"Generated {len(outputs)} public aggregate cross-model figures.")
    return 0


if __name__ == "__main__":
    main()
