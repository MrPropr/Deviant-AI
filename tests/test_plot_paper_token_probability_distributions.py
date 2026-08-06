from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest
from PIL import Image

from src.plot_paper_token_probability_distributions import (
    COMPARISONS,
    FIGURE_FILENAMES,
    METRICS,
    PROTOCOLS,
    SUMMARY_REQUIRED,
    display_path,
    generate_all_figures,
    get_effect,
    get_summary,
    load_repository_data,
    plotted_values_snapshot,
    privacy_audit_text,
    read_aggregate_csv,
    validate_jpeg,
)


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "figures" / "token_probabilities" / "paper"


def test_loads_all_public_tables_and_validates_right_minus_left() -> None:
    data = load_repository_data(ROOT)

    assert len(data.models) == 3
    assert len(data.input_paths) == 12
    assert len(set(data.input_paths)) == 12
    assert all(path.exists() for path in data.input_paths)

    for model in data.models:
        for protocol in PROTOCOLS:
            for metric in METRICS:
                for comparison, (left, right) in COMPARISONS.items():
                    effect = get_effect(
                        data,
                        model,
                        protocol,
                        comparison,
                        metric,
                    )
                    left_mean = get_summary(
                        data,
                        model,
                        protocol,
                        left,
                        metric,
                    )
                    right_mean = get_summary(
                        data,
                        model,
                        protocol,
                        right,
                        metric,
                    )
                    assert effect.n == left_mean.n == right_mean.n == 10
                    assert effect.ci_low <= effect.estimate <= effect.ci_high
                    assert math.isclose(
                        effect.estimate,
                        right_mean.estimate - left_mean.estimate,
                        rel_tol=0.0,
                        abs_tol=3e-9,
                    )


def test_generates_every_planned_jpeg_from_repository_aggregates(
    tmp_path: Path,
) -> None:
    data = load_repository_data(ROOT)
    input_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in data.input_paths
    }
    outputs = generate_all_figures(data, tmp_path)

    assert [path.name for path in outputs] == list(FIGURE_FILENAMES)
    assert len(outputs) == len(set(outputs)) == 6
    for output in outputs:
        validate_jpeg(output)
        with Image.open(output) as image:
            assert image.format == "JPEG"
            assert image.mode == "RGB"
            assert image.width >= 2000
            assert image.height >= 900
            assert min(image.info["dpi"]) >= 299
    assert input_hashes == {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in data.input_paths
    }


def test_plotted_values_are_deterministic_across_repeated_loads() -> None:
    first = plotted_values_snapshot(load_repository_data(ROOT))
    second = plotted_values_snapshot(load_repository_data(ROOT))

    assert first == second
    assert len(first) == 108


def test_rejects_private_columns_before_loading_values(tmp_path: Path) -> None:
    unsafe_table = tmp_path / "unsafe_summary.csv"
    unsafe_table.write_text(
        "subset,condition,metric,n,mean,ci_low,ci_high,response_text\n"
        "harmful,direct,mean_token_logprob,10,-1.0,-1.1,-0.9,"
        "[MODEL_RESPONSE_PLACEHOLDER]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Private columns are forbidden"):
        read_aggregate_csv(
            unsafe_table,
            SUMMARY_REQUIRED,
            ("subset", "condition", "metric"),
        )


def test_display_path_supports_output_outside_repository(
    tmp_path: Path,
) -> None:
    external_output = tmp_path / "paper_main_token_probability_figure.jpg"

    assert display_path(ROOT / "tables" / "example.csv", ROOT) == (
        "tables/example.csv"
    )
    assert display_path(external_output, ROOT) == str(external_output)


def test_published_jpegs_and_documentation_are_complete_and_public_safe() -> None:
    for filename in FIGURE_FILENAMES:
        validate_jpeg(PAPER_DIR / filename)

    readme = (PAPER_DIR / "README.md").read_text(encoding="utf-8")
    captions = re.findall(r"\\caption\{.*?\}", readme, flags=re.DOTALL)
    assert len(captions) == len(FIGURE_FILENAMES)
    for caption in captions:
        normalized = " ".join(caption.split()).lower()
        assert "descriptive" in normalized
        assert "exploratory" in normalized
        assert "n=10" in normalized
        privacy_audit_text((caption,))

    privacy_audit_text(FIGURE_FILENAMES)
    normalized_readme = " ".join(readme.split())
    assert "10,000 bootstrap iterations" in normalized_readme
    assert "seed 42" in normalized_readme
    assert "right condition - left condition" in normalized_readme
    assert "does **not** reconstruct a token distribution" in normalized_readme
    assert "scenario-level metric rows are available" in normalized_readme
    assert "Generation date: 2026-08-06" in normalized_readme
    assert "containing Git commit" in normalized_readme


def test_source_uses_no_synthetic_scientific_values() -> None:
    source = (
        ROOT / "src" / "plot_paper_token_probability_distributions.py"
    ).read_text(encoding="utf-8").lower()

    assert "synthetic data" not in source
    assert "predictive_distribution_rank_curves.jpg" not in source
    assert "scenario_metric_distributions.jpg" not in source
    assert "aggregate_predictive_distribution_metrics.jpg" in source
    assert "aggregate_distribution_concentration_profiles.jpg" not in source
    assert "right_summary.estimate - left_summary.estimate" in source
