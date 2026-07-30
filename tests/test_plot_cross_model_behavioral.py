from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from src.plot_cross_model_behavioral import (
    EFFECT_FILENAME,
    METRIC_SPECS,
    format_value,
    generate_figures,
    load_metrics,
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
