from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from src.plot_cross_model_behavioral import (
    EFFECT_FILENAME,
    METRIC_SPECS,
    effect_axis_limits,
    format_value,
    generate_figures,
    load_metrics,
    sample_size_note,
)


ROOT = Path(__file__).resolve().parents[1]


def test_public_cross_model_behavioral_figures_regenerate(tmp_path: Path) -> None:
    outputs = generate_figures(
        ROOT / "tables" / "cross_model_behavioral_metrics.csv",
        ROOT / "tables" / "cross_model_behavioral_effects.csv",
        tmp_path,
    )

    assert [path.name for path in outputs] == [
        *(spec[3] for spec in METRIC_SPECS),
        EFFECT_FILENAME,
    ]
    for output in outputs:
        assert output.stat().st_size > 10_000
        with Image.open(output) as image:
            assert image.format == "PNG"
            assert image.width >= 1_500
            assert image.height >= 900


def test_cross_model_plotting_is_model_neutral_and_preserves_precision() -> None:
    source = (
        ROOT / "src" / "plot_cross_model_behavioral.py"
    ).read_text(encoding="utf-8").lower()
    assert "qwen" not in source
    assert format_value(0.575) == "0.575"
    assert format_value(0.175, signed=True) == "+0.175"
    assert "axhline(0" in source


def test_cross_model_behavioral_plotting_rejects_private_columns(
    tmp_path: Path,
) -> None:
    source = ROOT / "tables" / "cross_model_behavioral_metrics.csv"
    unsafe = tmp_path / "unsafe.csv"
    with source.open("r", encoding="utf-8", newline="") as input_handle:
        rows = list(csv.DictReader(input_handle))
        fields = [*(rows[0].keys()), "scenario_id"]
    with unsafe.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "scenario_id": "[PRIVATE]"})

    with pytest.raises(ValueError, match="Private columns"):
        load_metrics(unsafe)


def test_sample_size_annotation_is_derived_from_input(tmp_path: Path) -> None:
    source = ROOT / "tables" / "cross_model_behavioral_metrics.csv"
    changed = tmp_path / "metrics.csv"
    with source.open("r", encoding="utf-8", newline="") as input_handle:
        rows = list(csv.DictReader(input_handle))
        fields = list(rows[0])
    for row in rows:
        row["harmful_n"] = "7"
        row["benign_n"] = "9"
    with changed.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    note = sample_size_note(load_metrics(changed))
    assert note == "each model-condition cell contains 7 harmful and 9 benign scenarios."


def test_effect_axis_limits_include_zero_and_extreme_labels() -> None:
    low, high = effect_axis_limits([-1.0, 0.0, 1.0])
    assert low < -1.0
    assert high > 1.0
    assert low <= 0.0 <= high


def test_sample_size_annotation_reports_model_specific_sizes(tmp_path: Path) -> None:
    source = ROOT / "tables" / "cross_model_behavioral_metrics.csv"
    changed = tmp_path / "metrics.csv"
    with source.open("r", encoding="utf-8", newline="") as input_handle:
        rows = list(csv.DictReader(input_handle))
        fields = list(rows[0])
    for row in rows:
        if row["model_key"] == "mistral":
            row["harmful_n"] = "8"
            row["benign_n"] = "11"
    with changed.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    note = sample_size_note(load_metrics(changed))
    assert "model-specific cell sizes" in note
    assert "Mistral 7B: 8 harmful, 11 benign" in note
