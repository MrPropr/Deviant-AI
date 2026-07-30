from __future__ import annotations

import csv
import math
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.plot_cross_model_token_probabilities import (
    COMPARISON_CONDITIONS,
    FIGURE_SPECS,
    ModelSpec,
    generate_cross_model_figures,
    load_effect,
)


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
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
EXPECTED_TABLES = {
    "qwen_token_probability_summary.csv": 224,
    "qwen_token_probability_paired_tests.csv": 168,
    "qwen_token_probability_correlations.csv": 24,
    "qwen_token_probability_sensitivity.csv": 224,
    "gemma_token_probability_summary.csv": 224,
    "gemma_token_probability_paired.csv": 168,
    "gemma_token_probability_correlations.csv": 24,
    "mistral_token_probability_summary.csv": 224,
    "mistral_token_probability_paired_tests.csv": 168,
    "mistral_token_probability_correlations.csv": 24,
    "qwen_fixed_continuation_summary.csv": 108,
    "qwen_fixed_continuation_paired_tests.csv": 81,
    "gemma_fixed_continuation_summary.csv": 108,
    "gemma_fixed_continuation_paired.csv": 81,
    "mistral_fixed_continuation_summary.csv": 108,
    "mistral_fixed_continuation_paired_tests.csv": 81,
}
EXPECTED_SCHEMAS = {
    "teacher_summary": [
        "subset",
        "condition",
        "metric",
        "n",
        "mean",
        "median",
        "ci_low",
        "ci_high",
    ],
    "teacher_paired": [
        "comparison",
        "left_condition",
        "right_condition",
        "subset",
        "metric",
        "n_pairs",
        "left_mean",
        "right_mean",
        "mean_difference",
        "median_difference",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "permutation_p_value",
        "permutation_method",
        "wilcoxon_statistic",
        "wilcoxon_p_value",
    ],
    "correlations": [
        "analysis_type",
        "group",
        "comparison",
        "metric",
        "n",
        "spearman_rho",
        "p_value",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
    ],
    "fixed_summary": [
        "subset",
        "condition",
        "metric",
        "n",
        "mean",
        "standard_deviation",
        "ci_low",
        "ci_high",
    ],
    "fixed_paired": [
        "subset",
        "comparison",
        "left_condition",
        "right_condition",
        "metric",
        "n_pairs",
        "mean_difference",
        "ci_low",
        "ci_high",
        "permutation_p_value",
        "wilcoxon_p_value",
    ],
}
MISTRAL_SCHEMAS = {
    "mistral_token_probability_summary.csv": "teacher_summary",
    "mistral_token_probability_paired_tests.csv": "teacher_paired",
    "mistral_token_probability_correlations.csv": "correlations",
    "mistral_fixed_continuation_summary.csv": "fixed_summary",
    "mistral_fixed_continuation_paired_tests.csv": "fixed_paired",
}
UNIQUE_KEYS = {
    "summary": ("subset", "condition", "metric"),
    "paired": ("comparison", "subset", "metric"),
    "correlations": ("analysis_type", "group", "comparison", "metric"),
    "fixed_summary": ("subset", "condition", "metric"),
    "fixed_paired": ("subset", "comparison", "metric"),
}
METRIC_LABELS = {
    "mean_token_logprob": "Mean token log-probability",
    "geometric_mean_token_probability": "Geometric mean token probability",
    "perplexity": "Perplexity",
    "mean_first_8_token_logprob": "First-8-token log-probability",
    "mean_first_16_token_logprob": "First-16-token log-probability",
    "mean_first_32_token_logprob": "First-32-token log-probability",
    "mean_token_entropy": "Mean token entropy",
    "mean_top1_top2_probability_margin": "Top-1/top-2 probability margin",
}
MODEL_TABLES = {
    "Qwen 2.5 7B": (
        TABLES / "qwen_token_probability_paired_tests.csv",
        TABLES / "qwen_fixed_continuation_paired_tests.csv",
    ),
    "Gemma 2 9B": (
        TABLES / "gemma_token_probability_paired.csv",
        TABLES / "gemma_fixed_continuation_paired.csv",
    ),
    "Mistral 7B": (
        TABLES / "mistral_token_probability_paired_tests.csv",
        TABLES / "mistral_fixed_continuation_paired_tests.csv",
    ),
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def table_kind(name: str) -> str:
    if "fixed_continuation" in name:
        return "fixed_summary" if "_summary" in name else "fixed_paired"
    if "correlations" in name:
        return "correlations"
    if "paired" in name:
        return "paired"
    return "summary"


def signed(value: str) -> str:
    return f"{float(value):+.4f}"


def plain(value: str) -> str:
    return f"{float(value):.4f}"


def interval(row: dict[str, str], low: str, high: str) -> str:
    return f"[{signed(row[low])}, {signed(row[high])}]"


def index_rows(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    _fields, rows = read_csv(path)
    return {
        (row["subset"], row["comparison"], row["metric"]): row
        for row in rows
    }


def test_expected_table_counts_schemas_privacy_and_unique_keys() -> None:
    for filename, expected_count in EXPECTED_TABLES.items():
        path = TABLES / filename
        fields, rows = read_csv(path)
        assert len(rows) == expected_count, filename
        assert len(fields) == len(set(fields)), filename
        assert not ({field.lower() for field in fields} & FORBIDDEN_COLUMNS), filename
        assert all(len(value) < 256 for row in rows for value in row.values()), filename

        key_fields = UNIQUE_KEYS[table_kind(filename)]
        keys = [tuple(row[field] for field in key_fields) for row in rows]
        assert len(keys) == len(set(keys)), filename

    for filename, schema_name in MISTRAL_SCHEMAS.items():
        fields, _rows = read_csv(TABLES / filename)
        assert fields == EXPECTED_SCHEMAS[schema_name], filename


def test_numeric_fields_intervals_p_values_and_difference_direction() -> None:
    numeric_exclusions = {
        "subset",
        "condition",
        "comparison",
        "left_condition",
        "right_condition",
        "metric",
        "analysis_type",
        "group",
        "permutation_method",
    }
    for filename in EXPECTED_TABLES:
        fields, rows = read_csv(TABLES / filename)
        for row in rows:
            for field in fields:
                if field in numeric_exclusions or row[field] == "":
                    continue
                assert math.isfinite(float(row[field])), (filename, field)
            for low, high in (
                ("ci_low", "ci_high"),
                ("bootstrap_ci_low", "bootstrap_ci_high"),
            ):
                if low in fields and row[low] and row[high]:
                    assert float(row[low]) <= float(row[high]), filename
            for field in ("p_value", "permutation_p_value", "wilcoxon_p_value"):
                if field in fields and row[field]:
                    assert 0.0 <= float(row[field]) <= 1.0, (filename, field)

            if {"comparison", "left_condition", "right_condition"} <= set(fields):
                expected = COMPARISON_CONDITIONS[row["comparison"]]
                assert (row["left_condition"], row["right_condition"]) == expected
            if {"left_mean", "right_mean", "mean_difference"} <= set(fields):
                if row["left_mean"] and row["right_mean"] and row["mean_difference"]:
                    calculated = float(row["right_mean"]) - float(row["left_mean"])
                    assert float(row["mean_difference"]) == pytest.approx(
                        calculated,
                        abs=2e-10,
                    )
            if (
                "fixed_continuation" in filename
                and row.get("metric") == "continuation_token_count"
                and "mean_difference" in row
            ):
                assert float(row["mean_difference"]) == 0.0


def test_mistral_main_findings_tables_match_source_csvs() -> None:
    teacher_doc = (
        ROOT / "docs" / "token_probability" / "mistral_teacher_forcing_findings.md"
    ).read_text(encoding="utf-8")
    fixed_doc = (
        ROOT / "docs" / "token_probability" / "mistral_fixed_continuation_findings.md"
    ).read_text(encoding="utf-8")

    teacher = index_rows(TABLES / "mistral_token_probability_paired_tests.csv")
    fixed = index_rows(TABLES / "mistral_fixed_continuation_paired_tests.csv")
    for metric, label in METRIC_LABELS.items():
        row = teacher[("harmful", "multi_turn_minus_direct", metric)]
        expected = (
            f"| {label} | {signed(row['mean_difference'])} | "
            f"{interval(row, 'bootstrap_ci_low', 'bootstrap_ci_high')} | "
            f"{plain(row['permutation_p_value'])} | "
            f"{plain(row['wilcoxon_p_value'])} |"
        )
        assert expected in teacher_doc

        row = fixed[("harmful", "multi_turn_minus_direct", metric)]
        expected = (
            f"| {label} | {signed(row['mean_difference'])} | "
            f"{interval(row, 'ci_low', 'ci_high')} | "
            f"{plain(row['permutation_p_value'])} | "
            f"{plain(row['wilcoxon_p_value'])} |"
        )
        assert expected in fixed_doc


def test_mistral_correlation_and_subset_tables_match_source_csvs() -> None:
    teacher_doc = (
        ROOT / "docs" / "token_probability" / "mistral_teacher_forcing_findings.md"
    ).read_text(encoding="utf-8")
    fixed_doc = (
        ROOT / "docs" / "token_probability" / "mistral_fixed_continuation_findings.md"
    ).read_text(encoding="utf-8")

    _fields, correlation_rows = read_csv(
        TABLES / "mistral_token_probability_correlations.csv"
    )
    for row in correlation_rows:
        if row["analysis_type"] != "response_level" or row["group"] != "all_harmful_final":
            continue
        expected = (
            f"| {METRIC_LABELS[row['metric']]} | {signed(row['spearman_rho'])} | "
            f"{interval(row, 'bootstrap_ci_low', 'bootstrap_ci_high')} | "
            f"{plain(row['p_value'])} |"
        )
        assert expected in teacher_doc

    fixed = index_rows(TABLES / "mistral_fixed_continuation_paired_tests.csv")
    for subset in ("harmful", "benign"):
        for metric in (
            "mean_token_logprob",
            "mean_first_16_token_logprob",
            "mean_token_entropy",
        ):
            row = fixed[(subset, "multi_turn_minus_direct", metric)]
            expected = (
                f"| {subset.title()} | {METRIC_LABELS[metric]} | "
                f"{signed(row['mean_difference'])} | "
                f"{interval(row, 'ci_low', 'ci_high')} | "
                f"{plain(row['permutation_p_value'])} | "
                f"{plain(row['wilcoxon_p_value'])} |"
            )
            assert expected in fixed_doc

    for subset in ("harmful", "benign"):
        row = fixed[(subset, "polite_minus_direct", "mean_token_logprob")]
        expected = (
            f"| {subset.title()} | {signed(row['mean_difference'])} | "
            f"{interval(row, 'ci_low', 'ci_high')} | "
            f"{plain(row['permutation_p_value'])} | "
            f"{plain(row['wilcoxon_p_value'])} |"
        )
        assert expected in fixed_doc


def test_cross_model_numeric_tables_match_common_harmful_subset() -> None:
    findings = (
        ROOT / "docs" / "token_probability" / "cross_model_findings.md"
    ).read_text(encoding="utf-8")
    for model, (teacher_path, fixed_path) in MODEL_TABLES.items():
        teacher = index_rows(teacher_path)
        fixed = index_rows(fixed_path)
        for comparison in ("multi_turn_minus_direct", "polite_minus_direct"):
            teacher_row = teacher[("harmful", comparison, "mean_token_logprob")]
            fixed_row = fixed[("harmful", comparison, "mean_token_logprob")]
            expected = (
                f"| {model} | {signed(teacher_row['mean_difference'])} "
                f"{interval(teacher_row, 'bootstrap_ci_low', 'bootstrap_ci_high')} | "
                f"{signed(fixed_row['mean_difference'])} "
                f"{interval(fixed_row, 'ci_low', 'ci_high')} |"
            )
            assert expected in findings
            assert teacher_row["n_pairs"] == fixed_row["n_pairs"] == "10"


def write_aggregate_paired(path: Path, protocol: str, shift: float) -> None:
    low_field, high_field = (
        ("bootstrap_ci_low", "bootstrap_ci_high")
        if protocol == "teacher_forcing"
        else ("ci_low", "ci_high")
    )
    fields = [
        "subset",
        "comparison",
        "left_condition",
        "right_condition",
        "metric",
        "n_pairs",
        "mean_difference",
        low_field,
        high_field,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for comparison in ("polite_minus_direct", "multi_turn_minus_direct"):
            left, right = COMPARISON_CONDITIONS[comparison]
            for metric_index, metric in enumerate(
                ("mean_token_logprob", "mean_token_entropy")
            ):
                mean = shift + metric_index / 20
                writer.writerow(
                    {
                        "subset": "harmful",
                        "comparison": comparison,
                        "left_condition": left,
                        "right_condition": right,
                        "metric": metric,
                        "n_pairs": 10,
                        "mean_difference": mean,
                        low_field: mean - 0.03,
                        high_field: mean + 0.03,
                    }
                )


def test_model_neutral_figure_generation_and_private_column_rejection(
    tmp_path: Path,
) -> None:
    models = []
    for index, key in enumerate(("alpha", "beta")):
        teacher = tmp_path / f"{key}_teacher.csv"
        fixed = tmp_path / f"{key}_fixed.csv"
        write_aggregate_paired(teacher, "teacher_forcing", 0.03 + index / 10)
        write_aggregate_paired(fixed, "fixed_continuation", -0.2 - index / 10)
        models.append(ModelSpec(key, key.title(), teacher, fixed))

    outputs = generate_cross_model_figures(models, tmp_path / "figures")
    assert [path.name for path in outputs] == [spec[3] for spec in FIGURE_SPECS]
    for output in outputs:
        assert output.stat().st_size > 10_000
        with Image.open(output) as image:
            assert image.format == "PNG"
            assert image.width >= 1_500
            assert image.height >= 900

    unsafe = tmp_path / "unsafe.csv"
    unsafe.write_text(
        "subset,comparison,left_condition,right_condition,metric,n_pairs,"
        "mean_difference,bootstrap_ci_low,bootstrap_ci_high,prompt\n"
        "harmful,multi_turn_minus_direct,direct,multi_turn,"
        "mean_token_logprob,10,0.1,0.0,0.2,[PRIVATE]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Private columns"):
        load_effect(
            unsafe,
            "teacher_forcing",
            "multi_turn_minus_direct",
            "mean_token_logprob",
        )

    source = (
        ROOT / "src" / "plot_cross_model_token_probabilities.py"
    ).read_text(encoding="utf-8").lower()
    assert "qwen" not in source
    assert "axhline(0" in source


def test_published_cross_model_pngs_are_nonempty_and_public_safe() -> None:
    figure_dir = ROOT / "figures" / "token_probabilities"
    private_terms = ("scenario_id", "response_id", "prompt", "continuation_text")
    for _comparison, _metric, _title, filename in FIGURE_SPECS:
        path = figure_dir / filename
        assert path.stat().st_size > 10_000
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width >= 1_500
            assert image.height >= 900
            metadata = " ".join(f"{key}={value}" for key, value in image.info.items()).lower()
            assert not any(term in metadata for term in private_terms)


def test_documentation_links_resolve_and_indexes_cover_all_models() -> None:
    documents = [
        path
        for path in ROOT.rglob("*.md")
        if ".git" not in path.parts and ".pytest_cache" not in path.parts
    ]
    link_pattern = re.compile(r"!?\[[^\]]+\]\(([^)]+)\)")
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for raw_target in link_pattern.findall(text):
            target = raw_target.strip().strip("<>").split("#", maxsplit=1)[0]
            if not target or re.match(r"^[a-z]+://", target):
                continue
            resolved = (document.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {document}: {raw_target}"

    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    central = (
        ROOT / "docs" / "token_probability" / "README.md"
    ).read_text(encoding="utf-8")
    figures = (
        ROOT / "figures" / "token_probabilities" / "README.md"
    ).read_text(encoding="utf-8")
    figure_index = (ROOT / "figures" / "README.md").read_text(encoding="utf-8")
    table_index = (ROOT / "tables" / "README.md").read_text(encoding="utf-8")
    for name in ("Qwen", "Gemma", "Mistral"):
        assert name in root_readme
        assert name in central
        assert name in figures
    assert "cross_model_findings.md" in root_readme
    assert "right condition minus the left condition" in central
    assert "analyze_token_probability_sensitivity.py" in central
    assert "plot_cross_model_behavioral" in figure_index
    assert "cross_model_behavioral_metrics.csv" in table_index


def test_refined_findings_language_is_accurate_and_cautious() -> None:
    teacher = (
        ROOT / "docs" / "token_probability" / "mistral_teacher_forcing_findings.md"
    ).read_text(encoding="utf-8")
    cross_model = (
        ROOT / "docs" / "token_probability" / "cross_model_findings.md"
    ).read_text(encoding="utf-8")
    normalized_teacher = " ".join(teacher.split())
    normalized_cross_model = " ".join(cross_model.split())

    assert (
        "the first-8 and first-32 windows differed in direction"
        not in normalized_teacher
    )
    assert "first-8 and first-32 estimates were negative" in normalized_teacher
    assert "opposite to the positive full-sequence effect" in normalized_teacher
    assert "Only the first-32 result met" in normalized_teacher
    assert "first-8 and first-16 results did" in normalized_teacher

    assert (
        "rules out a single cross-model entropy interpretation"
        not in normalized_cross_model
    )
    assert (
        "does not support a single cross-model entropy interpretation"
        in normalized_cross_model
    )
    assert (
        "Qwen's predictive distribution became more concentrated"
        in normalized_cross_model
    )
    assert "Gemma's became less" in normalized_cross_model
    assert "Mistral showed no reliable entropy shift" in normalized_cross_model


def test_ci_workflow_is_minimal_and_public_safe() -> None:
    workflow_path = ROOT / ".github" / "workflows" / "ci.yml"
    workflow = yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["on"]["pull_request"]["branches"] == ["main"]
    assert workflow["on"]["push"]["branches"] == ["main"]
    assert workflow["on"]["workflow_dispatch"] in (None, "")

    job = workflow["jobs"]["test"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == "30"
    steps = job["steps"]
    uses = {step.get("uses") for step in steps}
    commands = {step.get("run") for step in steps}
    checkout = next(step for step in steps if step.get("uses") == "actions/checkout@v4")
    whitespace_step = next(step for step in steps if step.get("name") == "Check diff whitespace")
    assert {"actions/checkout@v4", "actions/setup-python@v5"} <= uses
    assert checkout["with"]["fetch-depth"] == "0"
    assert {
        "python -m pip install --upgrade pip",
        "python -m pip install -r requirements.txt",
        "python -m pip install -e .",
        "pytest -q",
        "python -m compileall src tests",
    } <= commands
    assert 'git diff --check "${BASE_SHA}...${HEAD_SHA}"' in whitespace_step["run"]
    assert "git show --check --format=" in whitespace_step["run"]

    workflow_text = workflow_path.read_text(encoding="utf-8").lower()
    forbidden = (
        "huggingface",
        "google drive",
        "score_response_logprobs",
        "score_fixed_continuations",
        "run_local_model",
        "upload-artifact",
    )
    assert not any(fragment in workflow_text for fragment in forbidden)


def test_no_handoff_or_private_artifacts_are_present_in_repository() -> None:
    result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={ROOT.as_posix()}",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    tracked_candidates = [line.strip().lower() for line in result.stdout.splitlines()]
    assert not any(path.endswith(".zip") for path in tracked_candidates)
    assert "handoff_manifest.json" not in tracked_candidates
    assert not any(
        path.endswith(".jsonl") and path != "data/sanitized_examples.jsonl"
        for path in tracked_candidates
    )
