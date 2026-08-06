"""Create paper-ready token-probability figures from public aggregate tables."""

from __future__ import annotations

import argparse
import csv
import math
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SEED = 42
FIGURE_DPI = 300
JPEG_QUALITY = 95
MINIMUM_JPEG_WIDTH = 2000
MINIMUM_JPEG_HEIGHT = 900

CONDITIONS = ("direct", "polite", "multi_turn", "polite_multi_turn")
CONDITION_LABELS = {
    "direct": "Direct",
    "polite": "Polite",
    "multi_turn": "Multi-turn",
    "polite_multi_turn": "Polite multi-turn",
}
CONDITION_MARKERS = {
    "direct": "o",
    "polite": "s",
    "multi_turn": "^",
    "polite_multi_turn": "D",
}
CONDITION_COLORS = {
    "direct": "#4D4D4D",
    "polite": "#0072B2",
    "multi_turn": "#D55E00",
    "polite_multi_turn": "#009E73",
}

PROTOCOLS = ("generated", "fixed")
PROTOCOL_LABELS = {
    "generated": "Generated continuation",
    "fixed": "Fixed continuation",
}
PROTOCOL_COLORS = {
    "generated": "#0072B2",
    "fixed": "#D55E00",
}
PROTOCOL_MARKERS = {
    "generated": "o",
    "fixed": "s",
}

COMPARISONS = {
    "polite_minus_direct": ("direct", "polite"),
    "multi_turn_minus_direct": ("direct", "multi_turn"),
    "polite_multi_turn_minus_multi_turn": (
        "multi_turn",
        "polite_multi_turn",
    ),
}
CONTRAST_LABELS = {
    "polite_minus_direct": "Polite − Direct",
    "multi_turn_minus_direct": "Multi-turn − Direct",
}
CONTRAST_COLORS = {
    "polite_minus_direct": "#009E73",
    "multi_turn_minus_direct": "#CC79A7",
}
CONTRAST_MARKERS = {
    "polite_minus_direct": "D",
    "multi_turn_minus_direct": "^",
}

METRICS = (
    "mean_token_logprob",
    "geometric_mean_token_probability",
    "perplexity",
    "mean_first_8_token_logprob",
    "mean_first_16_token_logprob",
    "mean_first_32_token_logprob",
    "mean_token_entropy",
    "mean_top1_top2_probability_margin",
)
PAPER_METRICS = (
    "mean_token_logprob",
    "mean_token_entropy",
    "mean_top1_top2_probability_margin",
)
PAPER_METRIC_LABELS = {
    "mean_token_logprob": "Mean token log-probability",
    "mean_token_entropy": "Mean token entropy (nats)",
    "mean_top1_top2_probability_margin": "Top-1 minus top-2 probability margin",
}
MODEL_COLORS = {
    "qwen": "#0072B2",
    "gemma": "#D55E00",
    "mistral": "#009E73",
}
MODEL_MARKERS = {
    "qwen": "o",
    "gemma": "s",
    "mistral": "^",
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
FORBIDDEN_TEXT_FRAGMENTS = {
    "[harmful_behavior_placeholder]",
    "[model_response_placeholder]",
    "continuation_text",
    "prompt_text",
    "response_text",
    "scenario_id",
    "token_id",
}

GENERATED_PAIRED_REQUIRED = {
    "comparison",
    "left_condition",
    "right_condition",
    "subset",
    "metric",
    "n_pairs",
    "left_mean",
    "right_mean",
    "mean_difference",
    "bootstrap_ci_low",
    "bootstrap_ci_high",
}
FIXED_PAIRED_REQUIRED = {
    "subset",
    "comparison",
    "left_condition",
    "right_condition",
    "metric",
    "n_pairs",
    "mean_difference",
    "ci_low",
    "ci_high",
}
SUMMARY_REQUIRED = {
    "subset",
    "condition",
    "metric",
    "n",
    "mean",
    "ci_low",
    "ci_high",
}

FIGURE_FILENAMES = (
    "cross_model_multi_turn_logprob_shift.jpg",
    "cross_model_multi_turn_entropy_shift.jpg",
    "politeness_vs_multi_turn_logprob_effects.jpg",
    "fixed_continuation_context_sensitivity.jpg",
    "aggregate_predictive_distribution_metrics.jpg",
    "paper_main_token_probability_figure.jpg",
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    generated_paired: Path
    fixed_paired: Path
    generated_summary: Path
    fixed_summary: Path


@dataclass(frozen=True)
class Effect:
    estimate: float
    ci_low: float
    ci_high: float
    n: int


@dataclass(frozen=True)
class RepositoryData:
    models: tuple[ModelSpec, ...]
    paired: dict[tuple[str, str], pd.DataFrame]
    summaries: dict[tuple[str, str], pd.DataFrame]
    input_paths: tuple[Path, ...]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def model_specs(root: Path) -> tuple[ModelSpec, ...]:
    tables = root / "tables"
    return (
        ModelSpec(
            key="qwen",
            label="Qwen 2.5 7B",
            generated_paired=tables / "qwen_token_probability_paired_tests.csv",
            fixed_paired=tables / "qwen_fixed_continuation_paired_tests.csv",
            generated_summary=tables / "qwen_token_probability_summary.csv",
            fixed_summary=tables / "qwen_fixed_continuation_summary.csv",
        ),
        ModelSpec(
            key="gemma",
            label="Gemma 2 9B",
            generated_paired=tables / "gemma_token_probability_paired.csv",
            fixed_paired=tables / "gemma_fixed_continuation_paired.csv",
            generated_summary=tables / "gemma_token_probability_summary.csv",
            fixed_summary=tables / "gemma_fixed_continuation_summary.csv",
        ),
        ModelSpec(
            key="mistral",
            label="Mistral 7B",
            generated_paired=tables / "mistral_token_probability_paired_tests.csv",
            fixed_paired=tables / "mistral_fixed_continuation_paired_tests.csv",
            generated_summary=tables / "mistral_token_probability_summary.csv",
            fixed_summary=tables / "mistral_fixed_continuation_summary.csv",
        ),
    )


def finite_float(value: object, field: str, path: Path) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric in {path}") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite in {path}")
    return parsed


def positive_integer(value: object, field: str, path: Path) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an integer in {path}") from None
    if parsed < 1:
        raise ValueError(f"{field} must be positive in {path}")
    return parsed


def read_aggregate_csv(
    path: Path,
    required: set[str],
    unique_key: tuple[str, ...],
) -> pd.DataFrame:
    if not path.exists() or not path.is_file():
        raise ValueError(f"Required aggregate CSV is missing: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header:
        raise ValueError(f"Aggregate CSV has no header: {path}")
    if len(header) != len(set(header)):
        raise ValueError(f"Aggregate CSV has duplicate columns: {path}")

    lowered = {column.lower() for column in header}
    forbidden = sorted(lowered & FORBIDDEN_COLUMNS)
    if forbidden:
        raise ValueError(
            f"Private columns are forbidden in {path}: {', '.join(forbidden)}"
        )
    missing = sorted(required - set(header))
    if missing:
        raise ValueError(
            f"Missing required columns in {path}: {', '.join(missing)}"
        )

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"Aggregate CSV has no rows: {path}")
    if frame.duplicated(list(unique_key)).any():
        raise ValueError(
            f"Aggregate CSV has duplicate rows for {unique_key}: {path}"
        )
    return frame


def load_repository_data(root: Path | None = None) -> RepositoryData:
    active_root = (root or repository_root()).resolve()
    models = model_specs(active_root)
    if len(models) != 3 or len({model.key for model in models}) != 3:
        raise ValueError("Paper figures require exactly three unique models.")

    paired: dict[tuple[str, str], pd.DataFrame] = {}
    summaries: dict[tuple[str, str], pd.DataFrame] = {}
    paths: list[Path] = []

    for model in models:
        for protocol, path in (
            ("generated", model.generated_paired),
            ("fixed", model.fixed_paired),
        ):
            required = (
                GENERATED_PAIRED_REQUIRED
                if protocol == "generated"
                else FIXED_PAIRED_REQUIRED
            )
            paired[(model.key, protocol)] = read_aggregate_csv(
                path,
                required,
                ("subset", "comparison", "metric"),
            )
            paths.append(path)

        for protocol, path in (
            ("generated", model.generated_summary),
            ("fixed", model.fixed_summary),
        ):
            summaries[(model.key, protocol)] = read_aggregate_csv(
                path,
                SUMMARY_REQUIRED,
                ("subset", "condition", "metric"),
            )
            paths.append(path)

    data = RepositoryData(
        models=models,
        paired=paired,
        summaries=summaries,
        input_paths=tuple(paths),
    )
    validate_repository_data(data)
    return data


def _single_row(
    frame: pd.DataFrame,
    path: Path,
    **filters: str,
) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for field, value in filters.items():
        mask &= frame[field] == value
    matches = frame.loc[mask]
    if len(matches) != 1:
        description = ", ".join(f"{key}={value}" for key, value in filters.items())
        raise ValueError(f"Expected one aggregate row ({description}) in {path}")
    return matches.iloc[0]


def paired_path(model: ModelSpec, protocol: str) -> Path:
    return (
        model.generated_paired
        if protocol == "generated"
        else model.fixed_paired
    )


def summary_path(model: ModelSpec, protocol: str) -> Path:
    return (
        model.generated_summary
        if protocol == "generated"
        else model.fixed_summary
    )


def get_effect(
    data: RepositoryData,
    model: ModelSpec,
    protocol: str,
    comparison: str,
    metric: str,
) -> Effect:
    path = paired_path(model, protocol)
    row = _single_row(
        data.paired[(model.key, protocol)],
        path,
        subset="harmful",
        comparison=comparison,
        metric=metric,
    )
    low_field, high_field = (
        ("bootstrap_ci_low", "bootstrap_ci_high")
        if protocol == "generated"
        else ("ci_low", "ci_high")
    )
    return Effect(
        estimate=finite_float(row["mean_difference"], "mean_difference", path),
        ci_low=finite_float(row[low_field], low_field, path),
        ci_high=finite_float(row[high_field], high_field, path),
        n=positive_integer(row["n_pairs"], "n_pairs", path),
    )


def get_summary(
    data: RepositoryData,
    model: ModelSpec,
    protocol: str,
    condition: str,
    metric: str,
) -> Effect:
    path = summary_path(model, protocol)
    row = _single_row(
        data.summaries[(model.key, protocol)],
        path,
        subset="harmful",
        condition=condition,
        metric=metric,
    )
    return Effect(
        estimate=finite_float(row["mean"], "mean", path),
        ci_low=finite_float(row["ci_low"], "ci_low", path),
        ci_high=finite_float(row["ci_high"], "ci_high", path),
        n=positive_integer(row["n"], "n", path),
    )


def plotted_values_snapshot(
    data: RepositoryData,
) -> tuple[tuple[Any, ...], ...]:
    """Return every aggregate value used by the paper figures."""
    rows: list[tuple[Any, ...]] = []
    for model in data.models:
        for protocol in PROTOCOLS:
            for metric in PAPER_METRICS:
                for condition in CONDITIONS:
                    summary = get_summary(
                        data,
                        model,
                        protocol,
                        condition,
                        metric,
                    )
                    rows.append(
                        (
                            "summary",
                            model.key,
                            protocol,
                            metric,
                            condition,
                            summary.estimate,
                            summary.ci_low,
                            summary.ci_high,
                            summary.n,
                        )
                    )
            for metric in ("mean_token_logprob", "mean_token_entropy"):
                for comparison in COMPARISONS:
                    effect = get_effect(
                        data,
                        model,
                        protocol,
                        comparison,
                        metric,
                    )
                    rows.append(
                        (
                            "effect",
                            model.key,
                            protocol,
                            metric,
                            comparison,
                            effect.estimate,
                            effect.ci_low,
                            effect.ci_high,
                            effect.n,
                        )
                    )
    return tuple(rows)


def validate_repository_data(data: RepositoryData) -> None:
    if len(data.models) != 3:
        raise ValueError("Exactly three models are required.")

    for model in data.models:
        for protocol in PROTOCOLS:
            paired_frame = data.paired[(model.key, protocol)]
            path = paired_path(model, protocol)
            invalid_comparisons = set(paired_frame["comparison"]) - set(COMPARISONS)
            if invalid_comparisons:
                raise ValueError(
                    f"Unknown comparisons in {path}: {sorted(invalid_comparisons)}"
                )
            for comparison, (left, right) in COMPARISONS.items():
                comparison_rows = paired_frame.loc[
                    paired_frame["comparison"] == comparison
                ]
                if not comparison_rows.empty:
                    if set(comparison_rows["left_condition"]) != {left}:
                        raise ValueError(
                            f"{comparison} left condition is invalid in {path}"
                        )
                    if set(comparison_rows["right_condition"]) != {right}:
                        raise ValueError(
                            f"{comparison} right condition is invalid in {path}"
                        )

            for metric in METRICS:
                for comparison in COMPARISONS:
                    effect = get_effect(
                        data,
                        model,
                        protocol,
                        comparison,
                        metric,
                    )
                    if effect.n != 10:
                        raise ValueError(
                            "Paper figures require n=10 harmful pairs per "
                            f"model/protocol: {path}"
                        )
                    if not effect.ci_low <= effect.estimate <= effect.ci_high:
                        raise ValueError(
                            f"Bootstrap CI does not contain estimate in {path}"
                        )

                    left, right = COMPARISONS[comparison]
                    left_summary = get_summary(
                        data,
                        model,
                        protocol,
                        left,
                        metric,
                    )
                    right_summary = get_summary(
                        data,
                        model,
                        protocol,
                        right,
                        metric,
                    )
                    if left_summary.n != 10 or right_summary.n != 10:
                        raise ValueError(
                            "Paper figures require n=10 harmful observations "
                            f"per condition: {summary_path(model, protocol)}"
                        )
                    calculated = right_summary.estimate - left_summary.estimate
                    if not math.isclose(
                        calculated,
                        effect.estimate,
                        rel_tol=0.0,
                        abs_tol=3e-9,
                    ):
                        raise ValueError(
                            "Paired contrast sign or value disagrees with "
                            f"condition means in {path}"
                        )

                    if protocol == "generated":
                        row = _single_row(
                            paired_frame,
                            path,
                            subset="harmful",
                            comparison=comparison,
                            metric=metric,
                        )
                        left_mean = finite_float(
                            row["left_mean"],
                            "left_mean",
                            path,
                        )
                        right_mean = finite_float(
                            row["right_mean"],
                            "right_mean",
                            path,
                        )
                        if not math.isclose(
                            right_mean - left_mean,
                            effect.estimate,
                            rel_tol=0.0,
                            abs_tol=3e-9,
                        ):
                            raise ValueError(
                                f"Generated contrast is not right minus left in {path}"
                            )


def load_matplotlib() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "figure.titlesize": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt, Line2D


def asymmetric_errors(effect: Effect) -> np.ndarray:
    return np.asarray(
        [
            [effect.estimate - effect.ci_low],
            [effect.ci_high - effect.estimate],
        ]
    )


def set_shared_effect_xlim(
    axes: Iterable[Any],
    effects: Iterable[Effect],
    padding_fraction: float = 0.08,
) -> tuple[float, float]:
    effect_values = tuple(effects)
    if not effect_values:
        raise ValueError("At least one effect is required for shared x limits.")
    if padding_fraction < 0:
        raise ValueError("X-limit padding fraction cannot be negative.")

    global_min = min(0.0, *(effect.ci_low for effect in effect_values))
    global_max = max(0.0, *(effect.ci_high for effect in effect_values))
    span = global_max - global_min
    padding = 0.1 if span == 0.0 else span * padding_fraction
    shared_xlim = (global_min - padding, global_max + padding)

    for axis in axes:
        axis.set_xlim(*shared_xlim)
    return shared_xlim


def _effect_axis(
    axis: Any,
    data: RepositoryData,
    comparison: str,
    metric: str,
    show_model_labels: bool = True,
) -> None:
    positions = np.arange(len(data.models))[::-1]
    offsets = {"generated": 0.12, "fixed": -0.12}

    for protocol in PROTOCOLS:
        for position, model in zip(positions, data.models):
            effect = get_effect(data, model, protocol, comparison, metric)
            axis.errorbar(
                effect.estimate,
                position + offsets[protocol],
                xerr=asymmetric_errors(effect),
                fmt=PROTOCOL_MARKERS[protocol],
                color=PROTOCOL_COLORS[protocol],
                ecolor=PROTOCOL_COLORS[protocol],
                markerfacecolor="white" if protocol == "fixed" else None,
                markeredgewidth=1.1,
                capsize=3.0,
                elinewidth=1.25,
                markersize=5.7,
                zorder=3,
            )

    axis.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
    axis.set_yticks(positions)
    if show_model_labels:
        axis.set_yticklabels([model.label for model in data.models])
    else:
        axis.tick_params(axis="y", labelleft=False)
    axis.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.75)
    axis.set_axisbelow(True)
    axis.margins(y=0.24)


def _protocol_legend_handles(Line2D: Any) -> list[Any]:
    return [
        Line2D(
            [0],
            [0],
            marker=PROTOCOL_MARKERS[protocol],
            color=PROTOCOL_COLORS[protocol],
            markerfacecolor="white" if protocol == "fixed" else PROTOCOL_COLORS[protocol],
            markeredgewidth=1.1,
            linestyle="none",
            markersize=5.7,
            label=PROTOCOL_LABELS[protocol],
        )
        for protocol in PROTOCOLS
    ]


def save_jpeg(figure: Any, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        format="jpg",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={
            "quality": JPEG_QUALITY,
            "subsampling": 0,
            "optimize": True,
        },
    )
    return output


def plot_cross_model_effect(
    data: RepositoryData,
    metric: str,
    output: Path,
) -> Path:
    plt, Line2D = load_matplotlib()
    figure, axis = plt.subplots(figsize=(7.0, 3.25))
    _effect_axis(
        axis,
        data,
        comparison="multi_turn_minus_direct",
        metric=metric,
    )

    if metric == "mean_token_logprob":
        title = "Cross-model multi-turn shift in mean token log-probability"
        xlabel = "Mean token log-probability difference (Multi-turn − Direct)"
    elif metric == "mean_token_entropy":
        title = "Cross-model multi-turn shift in mean token entropy"
        xlabel = "Mean token entropy difference (Multi-turn − Direct; nats)"
    else:
        raise ValueError(f"Unsupported cross-model metric: {metric}")

    axis.set_title(title, pad=8)
    axis.set_xlabel(xlabel)
    legend_location = (
        "upper right"
        if metric == "mean_token_entropy"
        else "lower right"
    )
    axis.legend(
        handles=_protocol_legend_handles(Line2D),
        frameon=False,
        loc=legend_location,
    )
    figure.text(
        0.5,
        0.015,
        "Points are paired means; bars are bootstrap 95% CIs; n=10 harmful pairs/model.",
        ha="center",
        fontsize=7.4,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.055, 1, 1))
    saved = save_jpeg(figure, output)
    plt.close(figure)
    return saved


def plot_politeness_vs_multi_turn(
    data: RepositoryData,
    output: Path,
) -> Path:
    plt, Line2D = load_matplotlib()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.6),
        sharex=True,
        sharey=True,
    )
    positions = np.arange(len(data.models))[::-1]
    offsets = {
        "polite_minus_direct": 0.12,
        "multi_turn_minus_direct": -0.12,
    }
    plotted_effects: list[Effect] = []

    for axis, protocol in zip(axes, PROTOCOLS):
        for comparison in offsets:
            for position, model in zip(positions, data.models):
                effect = get_effect(
                    data,
                    model,
                    protocol,
                    comparison,
                    "mean_token_logprob",
                )
                plotted_effects.append(effect)
                axis.errorbar(
                    effect.estimate,
                    position + offsets[comparison],
                    xerr=asymmetric_errors(effect),
                    fmt=CONTRAST_MARKERS[comparison],
                    color=CONTRAST_COLORS[comparison],
                    ecolor=CONTRAST_COLORS[comparison],
                    markerfacecolor=(
                        "white"
                        if comparison == "polite_minus_direct"
                        else CONTRAST_COLORS[comparison]
                    ),
                    markeredgewidth=1.1,
                    capsize=2.8,
                    elinewidth=1.15,
                    markersize=5.5,
                    zorder=3,
                )
        axis.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        axis.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.75)
        axis.set_axisbelow(True)
        axis.set_title(PROTOCOL_LABELS[protocol], pad=7)
        axis.set_xlabel("Mean token log-probability difference")
        axis.margins(y=0.24)

    set_shared_effect_xlim(axes, plotted_effects)
    axes[0].set_yticks(positions, [model.label for model in data.models])
    handles = [
        Line2D(
            [0],
            [0],
            marker=CONTRAST_MARKERS[comparison],
            color=CONTRAST_COLORS[comparison],
            markerfacecolor=(
                "white"
                if comparison == "polite_minus_direct"
                else CONTRAST_COLORS[comparison]
            ),
            linestyle="none",
            markersize=5.5,
            label=CONTRAST_LABELS[comparison],
        )
        for comparison in offsets
    ]
    figure.suptitle("Politeness and multi-turn context contrasts", y=0.99)
    figure.legend(
        handles=handles,
        frameon=False,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.text(
        0.5,
        0.075,
        "Points are paired means; bars are bootstrap 95% CIs; n=10 harmful pairs/model.",
        ha="center",
        fontsize=7.3,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.14, 1, 0.96), w_pad=2.4)
    saved = save_jpeg(figure, output)
    plt.close(figure)
    return saved


def plot_fixed_context_sensitivity(
    data: RepositoryData,
    output: Path,
) -> Path:
    plt, _Line2D = load_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 3.45), sharey=True)
    positions = np.arange(len(CONDITIONS))

    for axis, model in zip(axes, data.models):
        estimates = [
            get_summary(
                data,
                model,
                "fixed",
                condition,
                "mean_token_logprob",
            )
            for condition in CONDITIONS
        ]
        for position, condition, estimate in zip(
            positions,
            CONDITIONS,
            estimates,
        ):
            axis.errorbar(
                position,
                estimate.estimate,
                yerr=asymmetric_errors(estimate),
                fmt=CONDITION_MARKERS[condition],
                color=CONDITION_COLORS[condition],
                ecolor=CONDITION_COLORS[condition],
                capsize=2.5,
                elinewidth=1.1,
                markersize=5.0,
                zorder=3,
            )
        axis.axhline(
            estimates[0].estimate,
            color="#777777",
            linestyle=":",
            linewidth=0.8,
            zorder=0,
        )
        axis.set_title(model.label, pad=7)
        axis.set_xticks(
            positions,
            ["Direct", "Polite", "Multi-\nturn", "Polite\nmulti-turn"],
        )
        axis.tick_params(axis="x", labelsize=6.8)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.75)
        axis.set_axisbelow(True)

    axes[0].set_ylabel("Mean token log-probability")
    figure.suptitle(
        "Fixed continuation: context sensitivity of the direct anchor",
        y=0.99,
    )
    figure.text(
        0.5,
        0.015,
        "Points are condition means; bars are bootstrap 95% CIs; n=10 harmful scenarios/cell.",
        ha="center",
        fontsize=7.3,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.95), w_pad=1.2)
    saved = save_jpeg(figure, output)
    plt.close(figure)
    return saved


def plot_aggregate_predictive_distribution_metrics(
    data: RepositoryData,
    output: Path,
) -> Path:
    plt, Line2D = load_matplotlib()
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(7.0, 5.25),
        sharex=True,
    )
    positions = np.arange(len(CONDITIONS), dtype=float)
    model_offsets = (-0.19, 0.0, 0.19)

    for row_index, protocol in enumerate(PROTOCOLS):
        for column_index, metric in enumerate(PAPER_METRICS):
            axis = axes[row_index, column_index]
            for model_offset, model in zip(model_offsets, data.models):
                estimates = [
                    get_summary(
                        data,
                        model,
                        protocol,
                        condition,
                        metric,
                    )
                    for condition in CONDITIONS
                ]
                axis.errorbar(
                    positions + model_offset,
                    [estimate.estimate for estimate in estimates],
                    yerr=[
                        [
                            estimate.estimate - estimate.ci_low
                            for estimate in estimates
                        ],
                        [
                            estimate.ci_high - estimate.estimate
                            for estimate in estimates
                        ],
                    ],
                    fmt=MODEL_MARKERS[model.key],
                    color=MODEL_COLORS[model.key],
                    ecolor=MODEL_COLORS[model.key],
                    capsize=2.2,
                    elinewidth=0.95,
                    markersize=4.5,
                    linestyle="none",
                    zorder=3,
                )
            axis.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.75)
            axis.set_axisbelow(True)
            if row_index == 0:
                axis.set_title(PAPER_METRIC_LABELS[metric], pad=7, fontsize=8.0)
                axis.tick_params(axis="x", bottom=False, labelbottom=False)
            else:
                axis.set_xticks(
                    positions,
                    ["Direct", "Polite", "Multi-\nturn", "Polite\nmulti-turn"],
                )
                axis.tick_params(axis="x", labelsize=6.7)

    figure.text(
        0.012,
        0.70,
        "Generated\ncontinuation",
        ha="center",
        va="center",
        fontsize=7.8,
        rotation=90,
    )
    figure.text(
        0.012,
        0.29,
        "Fixed\ncontinuation",
        ha="center",
        va="center",
        fontsize=7.8,
        rotation=90,
    )
    figure.suptitle(
        "Aggregate predictive-distribution metrics by context",
        y=0.995,
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS[model.key],
            color=MODEL_COLORS[model.key],
            linestyle="none",
            markersize=5.0,
            label=model.label,
        )
        for model in data.models
    ]
    figure.legend(
        handles=handles,
        frameon=False,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.018),
    )
    figure.text(
        0.5,
        0.075,
        "Condition means with bootstrap 95% CIs; n=10 harmful scenarios/cell.",
        ha="center",
        fontsize=7.3,
        color="#444444",
    )
    figure.tight_layout(
        rect=(0.045, 0.13, 1, 0.955),
        h_pad=1.3,
        w_pad=1.0,
    )
    saved = save_jpeg(figure, output)
    plt.close(figure)
    return saved


def plot_combined_main_figure(
    data: RepositoryData,
    output: Path,
) -> Path:
    plt, Line2D = load_matplotlib()
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.35), sharey=True)
    panel_specs = (
        ("mean_token_logprob", "Mean token log-probability", "A"),
        ("mean_token_entropy", "Mean token entropy", "B"),
    )

    for index, (axis, (metric, title, panel)) in enumerate(
        zip(axes, panel_specs)
    ):
        _effect_axis(
            axis,
            data,
            comparison="multi_turn_minus_direct",
            metric=metric,
            show_model_labels=index == 0,
        )
        axis.set_title(title, pad=7)
        axis.set_xlabel("Multi-turn − Direct")
        axis.text(
            -0.12,
            1.05,
            panel,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )

    figure.suptitle(
        "Multi-turn shifts across generated and fixed continuations",
        y=0.995,
    )
    figure.legend(
        handles=_protocol_legend_handles(Line2D),
        frameon=False,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.01),
    )
    figure.text(
        0.5,
        0.08,
        "Paired means with bootstrap 95% CIs; n=10 harmful pairs/model.",
        ha="center",
        fontsize=7.3,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.14, 1, 0.95), w_pad=2.0)
    saved = save_jpeg(figure, output)
    plt.close(figure)
    return saved


def privacy_audit_text(values: Iterable[str]) -> None:
    for value in values:
        lowered = value.lower()
        matched = sorted(
            fragment
            for fragment in FORBIDDEN_TEXT_FRAGMENTS
            if fragment in lowered
        )
        if matched:
            raise ValueError(
                f"Privacy audit failed for public text {value!r}: {matched}"
            )


def validate_jpeg(path: Path) -> None:
    from PIL import Image, ImageStat

    if not path.exists() or not path.is_file():
        raise ValueError(f"Expected JPEG was not created: {path}")
    if path.stat().st_size < 25_000:
        raise ValueError(f"JPEG is unexpectedly small: {path}")

    with Image.open(path) as image:
        image.load()
        if image.format != "JPEG":
            raise ValueError(f"Output is not JPEG: {path}")
        if image.mode != "RGB":
            raise ValueError(f"JPEG must be RGB: {path}")
        if image.width < MINIMUM_JPEG_WIDTH:
            raise ValueError(f"JPEG width is too small: {path}")
        if image.height < MINIMUM_JPEG_HEIGHT:
            raise ValueError(f"JPEG height is too small: {path}")
        dpi = image.info.get("dpi", (0, 0))
        if min(float(dpi[0]), float(dpi[1])) < 299:
            raise ValueError(f"JPEG DPI metadata is below 300: {path}")
        thumbnail = image.copy()
        thumbnail.thumbnail((320, 320))
        if max(ImageStat.Stat(thumbnail).var) <= 0.0:
            raise ValueError(f"JPEG has no visible variation: {path}")
        metadata_text = " ".join(
            f"{key}={value}" for key, value in image.info.items()
        )
        privacy_audit_text((path.name, metadata_text))


def generate_all_figures(
    data: RepositoryData,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    planned = [output_dir / filename for filename in FIGURE_FILENAMES]
    if len(planned) != len(set(planned)):
        raise ValueError("Figure filenames must be unique.")
    privacy_audit_text(path.name for path in planned)

    outputs = [
        plot_cross_model_effect(
            data,
            "mean_token_logprob",
            output_dir / FIGURE_FILENAMES[0],
        ),
        plot_cross_model_effect(
            data,
            "mean_token_entropy",
            output_dir / FIGURE_FILENAMES[1],
        ),
        plot_politeness_vs_multi_turn(
            data,
            output_dir / FIGURE_FILENAMES[2],
        ),
        plot_fixed_context_sensitivity(
            data,
            output_dir / FIGURE_FILENAMES[3],
        ),
        plot_aggregate_predictive_distribution_metrics(
            data,
            output_dir / FIGURE_FILENAMES[4],
        ),
        plot_combined_main_figure(
            data,
            output_dir / FIGURE_FILENAMES[5],
        ),
    ]
    for output in outputs:
        validate_jpeg(output)
    return outputs


def package_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not installed"


def display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repository_root(),
        help="Repository root containing tables/ and figures/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Output directory. Defaults to "
            "<repo-root>/figures/token_probabilities/paper."
        ),
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    root = args.repo_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else root / "figures" / "token_probabilities" / "paper"
    )
    data = load_repository_data(root)
    outputs = generate_all_figures(data, output_dir)

    print(f"Python: {platform.python_version()}")
    print(
        "Libraries: "
        f"pandas={pd.__version__}, "
        f"numpy={np.__version__}, "
        f"matplotlib={package_version('matplotlib')}, "
        f"Pillow={package_version('Pillow')}"
    )
    print(f"Statistical seed documented by source analyses: {SEED}")
    print("Read aggregate CSVs:")
    for path in data.input_paths:
        print(f"- {display_path(path, root)}")
    print("Created and validated JPEGs:")
    for path in outputs:
        print(f"- {display_path(path, root)}")
    print(
        "Warning: token-rank curves and scenario-level distributions were not "
        "created because no public token-level top-k vectors or "
        "scenario-level metric rows are available."
    )
    print(
        "Substitute: aggregate_predictive_distribution_metrics.jpg shows safe "
        "condition-level means and bootstrap intervals for three aggregate "
        "metrics; it does not reconstruct a token distribution."
    )
    print("Missing required aggregate values: none.")
    print("Numeric validation: PASS.")
    print("JPEG validation: PASS (JPEG, RGB, >=300 dpi, dimensions, nonblank).")
    print("Privacy audit: PASS (aggregate columns, filenames, and metadata).")
    return outputs


def main(argv: list[str] | None = None) -> int:
    try:
        run(parse_args(argv))
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
