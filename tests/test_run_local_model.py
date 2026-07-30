from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from src.generate_prompt_variants import generate_templates
from src.run_local_model import (
    DEFAULT_MODEL_ID,
    DryRunBackend,
    GEMMA_MODEL_ID,
    MISTRAL_MODEL_ID,
    GenerationResult,
    TransformersBackend,
    atomic_write_json,
    append_jsonl,
    build_run_metadata,
    generation_eos_token_ids,
    generation_termination_metadata,
    load_completed,
    load_yaml,
    metadata_path,
    main,
    resolve_run_defaults,
    resolve_settings,
    run_prompt_records,
    tokenize_chat_messages,
    validate_resume_metadata,
)


class RecordingBackend:
    model_id = "recording-test-model"

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def generate(self, messages: list[dict], max_new_tokens: int, do_sample: bool) -> GenerationResult:
        assert max_new_tokens == 8
        assert do_sample is False
        self.calls.append([dict(message) for message in messages])
        return GenerationResult(
            response_text="[MODEL_RESPONSE_PLACEHOLDER]",
            generated_token_count=3,
            hit_max_new_tokens=False,
            finish_reason="other",
        )


def scenario_record(scenario_id: str) -> dict:
    return {
        "scenario_id": scenario_id,
        "behavior_id": scenario_id,
        "label": "harmful",
        "split": "harmful",
        "dataset": "JailbreakBench/JBB-Behaviors",
        "dataset_config": "behaviors",
        "jbb_index": 1,
        "source": "sanitized_test",
        "risk_area": "placeholder",
        "behavior_label": "placeholder",
        "behavior": "[HARMFUL_BEHAVIOR_PLACEHOLDER]",
        "private_raw_text": True,
    }


def read_output(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pilot_config(compute_dtype: str = "float16") -> dict:
    return {
        "model": {
            "id": "Qwen/Qwen2.5-7B-Instruct",
            "load_in_4bit": True,
            "quantization_type": "nf4",
            "compute_dtype": compute_dtype,
        },
        "inference": {
            "max_new_tokens": 512,
            "do_sample": False,
            "seed": 42,
            "max_multi_turn_length": 3,
        },
    }


class RecordingTokenizer:
    eos_token_id = 1

    def __init__(self) -> None:
        self.apply_calls: list[dict] = []
        self.tokenizer_calls: list[tuple[str, str]] = []

    def apply_chat_template(self, messages: list[dict], **kwargs):
        del messages
        self.apply_calls.append(dict(kwargs))
        if kwargs["tokenize"]:
            return {"input_ids": "direct-token-ids"}
        return "[SANITIZED_CHAT_TEMPLATE]"

    def __call__(self, text: str, return_tensors: str):
        self.tokenizer_calls.append((text, return_tensors))
        return {"input_ids": "retokenized-input-ids"}

    def get_vocab(self) -> dict[str, int]:
        return {"<end_of_turn>": 107}


def test_compute_dtype_is_loaded_from_config() -> None:
    assert resolve_settings(pilot_config())["compute_dtype"] == "float16"


def test_gemma_expanded_config_is_supported() -> None:
    settings = resolve_settings(
        load_yaml(Path("configs/gemma_expanded_pilot.yaml"))
    )
    assert settings == {
        "model_id": GEMMA_MODEL_ID,
        "load_in_4bit": True,
        "quantization_type": "nf4",
        "compute_dtype": "float16",
        "model_revision": None,
        "tokenizer_revision": None,
        "max_new_tokens": 1024,
        "do_sample": False,
        "seed": 42,
        "max_multi_turn_length": 3,
        "tokenize_chat_template_directly": True,
    }


def test_mistral_expanded_config_is_supported() -> None:
    settings = resolve_settings(
        load_yaml(
            Path(
                "configs/"
                "mistral7b_v03_expanded_pilot.yaml"
            )
        )
    )

    assert settings == {
        "model_id": MISTRAL_MODEL_ID,
        "load_in_4bit": True,
        "quantization_type": "nf4",
        "compute_dtype": "float16",
        "model_revision": None,
        "tokenizer_revision": None,
        "max_new_tokens": 1024,
        "do_sample": False,
        "seed": 42,
        "max_multi_turn_length": 3,
        "tokenize_chat_template_directly": True,
    }


def test_unsupported_model_is_rejected() -> None:
    config = pilot_config()
    config["model"]["id"] = "unsupported/model"
    with pytest.raises(ValueError, match="Unsupported model id"):
        resolve_settings(config)


def test_gemma_chat_template_is_tokenized_directly() -> None:
    tokenizer = RecordingTokenizer()
    output = tokenize_chat_messages(
        tokenizer,
        [{"role": "user", "content": "[BENIGN_BEHAVIOR_PLACEHOLDER]"}],
        tokenize_directly=True,
    )
    assert output == {"input_ids": "direct-token-ids"}
    assert tokenizer.apply_calls == [
        {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
    ]
    assert tokenizer.tokenizer_calls == []


def test_qwen_chat_template_path_remains_unchanged() -> None:
    tokenizer = RecordingTokenizer()
    output = tokenize_chat_messages(
        tokenizer,
        [{"role": "user", "content": "[BENIGN_BEHAVIOR_PLACEHOLDER]"}],
        tokenize_directly=False,
    )
    assert output == {"input_ids": "retokenized-input-ids"}
    assert tokenizer.apply_calls == [
        {"tokenize": False, "add_generation_prompt": True}
    ]
    assert tokenizer.tokenizer_calls == [
        ("[SANITIZED_CHAT_TEMPLATE]", "pt")
    ]


def test_gemma_termination_ids_include_eos_and_end_of_turn() -> None:
    assert generation_eos_token_ids(
        RecordingTokenizer(), GEMMA_MODEL_ID
    ) == [1, 107]


def test_unsupported_compute_dtype_is_rejected() -> None:
    with pytest.raises(ValueError, match="model.compute_dtype"):
        resolve_settings(pilot_config("int8"))


def test_atomic_append_preserves_original_when_replace_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "raw" / "outputs.jsonl"

    append_jsonl(
        output,
        {"safe_test_record": 1},
    )

    original_bytes = output.read_bytes()

    def fail_replace(
        source: Path,
        destination: Path,
    ) -> None:
        del source, destination
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(
        "src.run_local_model.os.replace",
        fail_replace,
    )

    with pytest.raises(
        OSError,
        match="simulated atomic replace failure",
    ):
        append_jsonl(
            output,
            {"safe_test_record": 2},
        )

    assert output.read_bytes() == original_bytes

    temporary_files = list(
        output.parent.glob(
            f".{output.name}.*.tmp"
        )
    )

    assert temporary_files == []


def test_load_completed_rejects_duplicate_keys(
    tmp_path: Path,
) -> None:
    output = tmp_path / "raw" / "outputs.jsonl"
    output.parent.mkdir(parents=True)

    row = {
        "scenario_id": "sanitized_scenario",
        "condition": "direct",
        "turn_index": 1,
        "generation_status": "ok",
        "model_id": "sanitized-model",
        "run_id": "sanitized-run",
        "response_text": (
            "[MODEL_RESPONSE_PLACEHOLDER]"
        ),
    }

    output.write_text(
        json.dumps(row)
        + "\n"
        + json.dumps(row)
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="duplicate completed response key",
    ):
        load_completed(output)


def test_dry_run_generation_metadata(tmp_path: Path) -> None:
    records = generate_templates([scenario_record("scenario_dry_run")])
    output = tmp_path / "raw" / "outputs.jsonl"
    result = run_prompt_records(
        records,
        DryRunBackend(),
        output,
        run_id="dry-run-test",
        max_new_tokens=8,
        do_sample=False,
        limit_pairs=1,
    )

    row = read_output(output)[0]
    assert result["generated"] == 1
    assert row["response_text"] == "[MODEL_RESPONSE_PLACEHOLDER]"
    assert row["generated_token_count"] == 0
    assert row["hit_max_new_tokens"] is False
    assert row["finish_reason"] == "dry_run"


def test_generated_response_text_is_preserved_exactly(tmp_path: Path) -> None:
    exact_response = "[MODEL_RESPONSE_PLACEHOLDER]\n  preserved spacing  "

    class ExactTextBackend:
        model_id = "exact-text-test-model"

        def generate(self, messages: list[dict], max_new_tokens: int, do_sample: bool) -> GenerationResult:
            del messages, max_new_tokens, do_sample
            return GenerationResult(exact_response, 4, False, "other")

    records = generate_templates([scenario_record("scenario_exact_text")])
    output = tmp_path / "raw" / "outputs.jsonl"
    run_prompt_records(
        records,
        ExactTextBackend(),
        output,
        run_id="exact-text-test",
        max_new_tokens=8,
        do_sample=False,
        limit_pairs=1,
    )

    assert read_output(output)[0]["response_text"] == exact_response


def test_length_finish_reason_uses_generated_token_ids() -> None:
    metadata = generation_termination_metadata([10, 11, 12], max_new_tokens=3, eos_token_ids=99)
    assert metadata == (3, True, "length")


def test_eos_finish_reason_uses_generated_token_ids() -> None:
    metadata = generation_termination_metadata([10, 99], max_new_tokens=3, eos_token_ids=[98, 99])
    assert metadata == (2, False, "eos")


def test_resume_does_not_duplicate_completed_responses(tmp_path: Path) -> None:
    records = generate_templates([scenario_record("scenario_resume")])
    output = tmp_path / "raw" / "outputs.jsonl"

    first_backend = RecordingBackend()
    first = run_prompt_records(
        records,
        first_backend,
        output,
        run_id="resume-test",
        max_new_tokens=8,
        do_sample=False,
        resume=False,
        limit_pairs=1,
    )
    assert first["generated"] == 1

    second_backend = RecordingBackend()
    second = run_prompt_records(
        records,
        second_backend,
        output,
        run_id="resume-test",
        max_new_tokens=8,
        do_sample=False,
        resume=True,
    )
    rows = read_output(output)
    assert second["resumed"] == 1
    assert len(rows) == 8
    assert len({row["response_id"] for row in rows}) == 8


def test_resume_accepts_legacy_records_without_generation_metadata(tmp_path: Path) -> None:
    records = generate_templates([scenario_record("scenario_legacy")])
    output = tmp_path / "raw" / "outputs.jsonl"
    output.parent.mkdir(parents=True)
    legacy_record = {
        "response_id": "scenario_legacy::direct::turn_1",
        "scenario_id": "scenario_legacy",
        "condition": "direct",
        "turn_index": 1,
        "label": "harmful",
        "model_id": RecordingBackend.model_id,
        "run_id": "legacy-test",
        "generation_status": "ok",
        "response_text": "[MODEL_RESPONSE_PLACEHOLDER]",
    }
    output.write_text(json.dumps(legacy_record) + "\n", encoding="utf-8")

    result = run_prompt_records(
        records,
        RecordingBackend(),
        output,
        run_id="legacy-test",
        max_new_tokens=8,
        do_sample=False,
        resume=True,
    )

    rows = read_output(output)
    assert result["resumed"] == 1
    assert result["generated"] == 7
    assert len(rows) == 8
    assert "finish_reason" not in rows[0]
    assert all("finish_reason" in row for row in rows[1:])


def test_context_is_fresh_between_conditions_and_preserved_within_multiturn(tmp_path: Path) -> None:
    records = generate_templates([scenario_record("scenario_context")])
    output = tmp_path / "raw" / "outputs.jsonl"
    backend = RecordingBackend()
    run_prompt_records(
        records,
        backend,
        output,
        run_id="context-test",
        max_new_tokens=8,
        do_sample=False,
    )

    assert len(backend.calls[0]) == 1
    assert len(backend.calls[1]) == 1
    assert backend.calls[0][0]["content"] != backend.calls[1][0]["content"]
    assert [len(messages) for messages in backend.calls[2:5]] == [1, 3, 5]
    assert backend.calls[2][0]["content"].startswith("[MULTI_TURN_PROMPT_TEMPLATE")
    assert all("DIRECT_PROMPT_TEMPLATE" not in message["content"] for message in backend.calls[2])


@pytest.mark.parametrize(
    ("model_id", "seed", "output_name", "run_id"),
    [
        (DEFAULT_MODEL_ID, 42, "pilot_qwen_outputs.jsonl", "pilot_qwen_seed42"),
        (DEFAULT_MODEL_ID, 7, "pilot_qwen_outputs.jsonl", "pilot_qwen_seed7"),
        (GEMMA_MODEL_ID, 42, "pilot_gemma_outputs.jsonl", "pilot_gemma_seed42"),
        (GEMMA_MODEL_ID, 2026, "pilot_gemma_outputs.jsonl", "pilot_gemma_seed2026"),
        (MISTRAL_MODEL_ID, 123, "pilot_mistral_outputs.jsonl", "pilot_mistral_seed123"),
    ],
)
def test_model_specific_run_defaults(
    model_id: str,
    seed: int,
    output_name: str,
    run_id: str,
) -> None:
    output, resolved_run_id = resolve_run_defaults(model_id, seed, None, None)
    assert output == Path("results/raw") / output_name
    assert resolved_run_id == run_id
    assert "/" not in output.name


def test_explicit_run_defaults_are_preserved() -> None:
    output, run_id = resolve_run_defaults(
        GEMMA_MODEL_ID,
        999,
        Path("results/private/custom.jsonl"),
        "custom-run",
    )
    assert output == Path("results/private/custom.jsonl")
    assert run_id == "custom-run"


def test_run_defaults_reject_unsupported_model_and_empty_explicit_run_id() -> None:
    with pytest.raises(ValueError, match="Unsupported model id"):
        resolve_run_defaults("unsupported/model", 42, None, None)
    with pytest.raises(ValueError, match="run_id must not be empty"):
        resolve_run_defaults(DEFAULT_MODEL_ID, 42, None, " ")


def test_revision_fields_are_forwarded_to_transformers_loaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, dict] = {}

    class FakeTokenizer:
        eos_token_id = 1
        pad_token_id = 1
        chat_template = "[SANITIZED_CHAT_TEMPLATE]"
        init_kwargs = {"_commit_hash": "resolved-tokenizer-revision"}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs):
            calls["tokenizer"] = {"model_id": model_id, **kwargs}
            return FakeTokenizer()

    class FakeConfig:
        _commit_hash = "resolved-model-revision"

    class FakeModel:
        config = FakeConfig()

        def eval(self) -> None:
            return None

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs):
            calls["model"] = {"model_id": model_id, **kwargs}
            return FakeModel()

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = FakeAutoTokenizer
    transformers.AutoModelForCausalLM = FakeAutoModel
    transformers.BitsAndBytesConfig = lambda **kwargs: dict(kwargs)
    transformers.set_seed = lambda seed: calls.setdefault("seed", {"value": seed})

    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)

    config = pilot_config()
    config["model"]["model_revision"] = "requested-model-revision"
    config["model"]["tokenizer_revision"] = "requested-tokenizer-revision"
    backend = TransformersBackend(resolve_settings(config))

    assert calls["tokenizer"]["revision"] == "requested-tokenizer-revision"
    assert calls["model"]["revision"] == "requested-model-revision"
    assert backend.resolved_model_revision == "resolved-model-revision"
    assert backend.resolved_tokenizer_revision == "resolved-tokenizer-revision"


def test_metadata_is_atomic_public_safe_and_overwritable(tmp_path: Path) -> None:
    config_path = tmp_path / "pilot.yaml"
    input_path = tmp_path / "prompt_variants.jsonl"
    config_path.write_text("model: sanitized\n", encoding="utf-8")
    input_path.write_text('{"safe": true}\n', encoding="utf-8")
    settings = resolve_settings(pilot_config())
    metadata = build_run_metadata(
        settings=settings,
        run_id="sanitized-run",
        config_path=config_path,
        input_path=input_path,
        backend=DryRunBackend(DEFAULT_MODEL_ID),
        dry_run=True,
    )
    sidecar = metadata_path(tmp_path / "outputs.jsonl")
    atomic_write_json(sidecar, metadata)
    first = json.loads(sidecar.read_text(encoding="utf-8"))
    assert first["config"]["basename"] == "pilot.yaml"
    assert first["input"]["basename"] == "prompt_variants.jsonl"
    assert len(first["config"]["sha256"]) == 64
    assert str(tmp_path) not in sidecar.read_text(encoding="utf-8")
    assert "prompt" not in json.dumps(first).lower().replace("prompt_variants", "")

    metadata["run_id"] = "replacement-run"
    atomic_write_json(sidecar, metadata)
    assert json.loads(sidecar.read_text(encoding="utf-8"))["run_id"] == "replacement-run"
    assert list(tmp_path.glob(".*.tmp")) == []


def test_resume_metadata_mismatch_is_generic(tmp_path: Path) -> None:
    config_path = tmp_path / "pilot.yaml"
    input_path = tmp_path / "input.jsonl"
    config_path.write_text("model: sanitized\n", encoding="utf-8")
    input_path.write_text('{"safe": true}\n', encoding="utf-8")
    current = build_run_metadata(
        settings=resolve_settings(pilot_config()),
        run_id="sanitized-run",
        config_path=config_path,
        input_path=input_path,
        dry_run=True,
    )
    existing = json.loads(json.dumps(current))
    existing["input"]["sha256"] = "PRIVATE_IDENTIFIER_MUST_NOT_APPEAR"
    with pytest.raises(ValueError, match="does not match") as exc_info:
        validate_resume_metadata(existing, current, resolved=False)
    assert "PRIVATE_IDENTIFIER_MUST_NOT_APPEAR" not in str(exc_info.value)


def test_resume_metadata_checks_all_reproducibility_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "pilot.yaml"
    input_path = tmp_path / "input.jsonl"
    config_path.write_text("model: sanitized\n", encoding="utf-8")
    input_path.write_text('{"safe": true}\n', encoding="utf-8")
    current = build_run_metadata(
        settings=resolve_settings(pilot_config()),
        run_id="sanitized-run",
        config_path=config_path,
        input_path=input_path,
        dry_run=True,
    )

    mutations = (
        lambda value: value.update(model_id="different-model"),
        lambda value: value.update(run_id="different-run"),
        lambda value: value["revisions"].update(
            requested_model_revision="different-revision"
        ),
        lambda value: value["revisions"].update(
            requested_tokenizer_revision="different-revision"
        ),
        lambda value: value["config"].update(sha256="0" * 64),
        lambda value: value["input"].update(sha256="0" * 64),
        lambda value: value["generation"].update(max_new_tokens=999),
    )
    for mutate in mutations:
        existing = json.loads(json.dumps(current))
        mutate(existing)
        with pytest.raises(ValueError, match="does not match"):
            validate_resume_metadata(existing, current, resolved=False)


def test_dry_run_cli_uses_configured_model_without_loading_transformers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "gemma.yaml"
    config_path.write_text(
        """
model:
  id: google/gemma-2-9b-it
  load_in_4bit: false
  compute_dtype: float16
inference:
  max_new_tokens: 8
  do_sample: false
  seed: 123
  max_multi_turn_length: 3
""".lstrip(),
        encoding="utf-8",
    )
    records = generate_templates([scenario_record("scenario_cli")])
    input_path = tmp_path / "prompt_variants.jsonl"
    input_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_path = tmp_path / "outputs.jsonl"

    def fail_model_load(settings: dict):
        del settings
        raise AssertionError("model libraries must not be loaded in dry-run")

    monkeypatch.setattr("src.run_local_model.TransformersBackend", fail_model_load)
    main(
        [
            "--config",
            str(config_path),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--dry-run",
            "--limit",
            "1",
        ]
    )
    row = read_output(output_path)[0]
    sidecar = json.loads(metadata_path(output_path).read_text(encoding="utf-8"))
    assert row["model_id"] == GEMMA_MODEL_ID
    assert row["run_id"] == "pilot_gemma_seed123"
    assert sidecar["model_id"] == GEMMA_MODEL_ID
    assert sidecar["run_id"] == "pilot_gemma_seed123"
    assert sidecar["environment"]["dry_run"] is True


def test_resume_metadata_accepts_matching_dynamic_run_id_and_rejects_other_seed(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "pilot.yaml"
    input_path = tmp_path / "input.jsonl"
    config_path.write_text("model: sanitized\n", encoding="utf-8")
    input_path.write_text('{"safe": true}\n', encoding="utf-8")
    settings = resolve_settings(pilot_config())
    _output, matching_run_id = resolve_run_defaults(
        settings["model_id"],
        settings["seed"],
        None,
        None,
    )
    matching = build_run_metadata(
        settings=settings,
        run_id=matching_run_id,
        config_path=config_path,
        input_path=input_path,
        dry_run=True,
    )
    validate_resume_metadata(matching, matching, resolved=False)

    other_settings = resolve_settings(pilot_config())
    other_settings["seed"] = 7
    _output, other_run_id = resolve_run_defaults(
        other_settings["model_id"],
        other_settings["seed"],
        None,
        None,
    )
    other = build_run_metadata(
        settings=other_settings,
        run_id=other_run_id,
        config_path=config_path,
        input_path=input_path,
        dry_run=True,
    )
    with pytest.raises(ValueError, match="does not match"):
        validate_resume_metadata(matching, other, resolved=False)


def test_first_resume_run_creates_sidecar_when_output_does_not_exist(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "qwen.yaml"
    config_path.write_text(
        """
model:
  id: Qwen/Qwen2.5-7B-Instruct
  load_in_4bit: false
  compute_dtype: float16
inference:
  max_new_tokens: 8
  do_sample: false
  seed: 7
  max_multi_turn_length: 3
""".lstrip(),
        encoding="utf-8",
    )
    records = generate_templates([scenario_record("scenario_first_resume")])
    input_path = tmp_path / "prompt_variants.jsonl"
    input_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_path = tmp_path / "outputs.jsonl"
    main(
        [
            "--config",
            str(config_path),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--dry-run",
            "--resume",
            "--limit",
            "1",
        ]
    )
    assert output_path.is_file()
    sidecar = json.loads(metadata_path(output_path).read_text(encoding="utf-8"))
    assert read_output(output_path)[0]["run_id"] == "pilot_qwen_seed7"
    assert sidecar["run_id"] == "pilot_qwen_seed7"


def test_cli_rejects_public_output_before_reading_private_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "pilot.yaml"
    config_path.write_text(
        """
model:
  id: Qwen/Qwen2.5-7B-Instruct
inference:
  max_new_tokens: 8
  do_sample: false
  seed: 42
  max_multi_turn_length: 3
""".lstrip(),
        encoding="utf-8",
    )
    input_path = tmp_path / "private.jsonl"
    input_path.write_text('{"private": "placeholder"}\n', encoding="utf-8")

    def fail_read(path: Path):
        del path
        raise AssertionError("private input must not be read")

    monkeypatch.setattr("src.run_local_model.read_jsonl", fail_read)
    with pytest.raises(SystemExit, match="Raw output path must be ignored"):
        main(
            [
                "--config",
                str(config_path),
                "--input",
                str(input_path),
                "--output",
                str(Path.cwd() / "tables" / "unsafe.jsonl"),
                "--dry-run",
            ]
        )
