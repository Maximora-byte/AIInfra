from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aiinfra.config_schema import (
    IMMUTABLE_SHA_RE,
    ColabTrainPinsConfig,
    DataMixConfig,
    DataSourceSpec,
    EvalConfig,
    ExportConfig,
    HardwareConfig,
    HfPublishConfig,
    JudgeConfig,
    LocalGgufProfilesConfig,
    ModelConfig,
    RunConfig,
    ShortCompareRules,
    StageConfig,
    StorageConfig,
    load_run_config,
    load_yaml_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"

VERIFIED_OFFICIAL_SHA = "f8da4afee6ecfe80f98795d2685d1569a5a74a57"
VALID_TEMPLATE_SHA256 = "a" * 64


@pytest.mark.parametrize(
    "bad_revision",
    [
        "",
        "   ",
        "main",
        "master",
        "latest",
        "HEAD",
        "abc123",
        "F8DA4AF",
        "g8da4afee6ecfe80f98795d2685d1569a5a74a57",
        f"{VERIFIED_OFFICIAL_SHA}\n",
        "a" * 41,
    ],
)
def test_model_and_data_revision_reject_mutable_refs(bad_revision: str) -> None:
    assert IMMUTABLE_SHA_RE == r"^[0-9a-f]{7,40}$"

    with pytest.raises(ValidationError):
        ModelConfig(
            name="bad-model",
            repo_id="Qwen/Qwen3.8-27B",
            revision=bad_revision,
            template_source="Qwen/Qwen3.8-27B:chat_template.jinja",
            template_sha256=VALID_TEMPLATE_SHA256,
        )

    with pytest.raises(ValidationError):
        DataSourceSpec(
            name="bad-source",
            repo_id="org/dataset",
            revision=bad_revision,
            domain="security_code",
        )


def test_model_and_data_revision_accept_valid_immutable_shas() -> None:
    model = ModelConfig(
        name="good-model",
        repo_id="Qwen/Qwen3.8-27B",
        revision=VERIFIED_OFFICIAL_SHA,
        revision_verified=True,
        template_source="Qwen/Qwen3.8-27B:chat_template.jinja",
        template_sha256=VALID_TEMPLATE_SHA256,
    )
    assert model.revision == VERIFIED_OFFICIAL_SHA
    assert model.revision_verified is True

    source = DataSourceSpec(
        name="good-source",
        repo_id="org/dataset",
        revision="f8da4af",
        domain="coding",
    )
    assert source.revision == "f8da4af"
    assert source.revision_verified is False


def test_model_config_requires_template_pin() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(
            name="missing-template-source",
            repo_id="Qwen/Qwen3.8-27B",
            revision=VERIFIED_OFFICIAL_SHA,
            template_source="",
            template_sha256=VALID_TEMPLATE_SHA256,
        )

    with pytest.raises(ValidationError):
        ModelConfig(
            name="whitespace-template-source",
            repo_id="Qwen/Qwen3.8-27B",
            revision=VERIFIED_OFFICIAL_SHA,
            template_source="   ",
            template_sha256=VALID_TEMPLATE_SHA256,
        )

    for bad_sha256 in [
        "",
        "main",
        VERIFIED_OFFICIAL_SHA,
        "a" * 63,
        "a" * 65,
        "z" * 64,
        "A" * 64,
    ]:
        with pytest.raises(ValidationError):
            ModelConfig(
                name="bad-template-hash",
                repo_id="Qwen/Qwen3.8-27B",
                revision=VERIFIED_OFFICIAL_SHA,
                template_source="Qwen/Qwen3.8-27B:chat_template.jinja",
                template_sha256=bad_sha256,
            )


def test_judge_never_auto_enables_from_env_and_requires_explicit_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-never-auto-enable")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-auto-enable")

    default_judge = JudgeConfig()
    assert default_judge.enabled is False
    assert EvalConfig().judge.enabled is False

    # Missing provider
    with pytest.raises(ValidationError):
        JudgeConfig(enabled=True, model="gpt-5-mini", max_budget_usd=5.0)

    # Empty provider
    with pytest.raises(ValidationError):
        JudgeConfig(enabled=True, provider="  ", model="gpt-5-mini", max_budget_usd=5.0)

    # Missing model
    with pytest.raises(ValidationError):
        JudgeConfig(enabled=True, provider="openai", max_budget_usd=5.0)

    # Empty model
    with pytest.raises(ValidationError):
        JudgeConfig(enabled=True, provider="openai", model="", max_budget_usd=5.0)

    # Zero or negative budget
    for bad_budget in [0.0, -1.0]:
        with pytest.raises(ValidationError):
            JudgeConfig(
                enabled=True,
                provider="openai",
                model="gpt-5-mini",
                max_budget_usd=bad_budget,
            )

    valid_judge = JudgeConfig(
        enabled=True,
        provider="openai",
        model="gpt-5-mini",
        max_budget_usd=5.0,
    )
    assert valid_judge.enabled is True
    assert valid_judge.max_budget_usd == 5.0


def test_sft_stage_forbids_save_only_model() -> None:
    with pytest.raises(ValidationError):
        StageConfig(stage="sft", save_only_model=True)

    sft_default = StageConfig(stage="sft")
    assert sft_default.save_only_model is False


def test_unknown_fields_and_invalid_yaml_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        StageConfig(stage="sft", unknown_typo_field=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        HfPublishConfig(enabled=True, repo_id=None)

    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml_model(empty_yaml, StorageConfig)

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml_model(list_yaml, StorageConfig)


def test_all_shipped_yaml_configs_load_cleanly() -> None:
    # Models
    official = load_yaml_model(
        CONFIGS_DIR / "models" / "qwen38_27b_official.yaml", ModelConfig
    )
    assert official.repo_id == "Qwen/Qwen3.8-27B"
    assert official.revision == VERIFIED_OFFICIAL_SHA
    assert official.revision_verified is True
    assert official.backend == "unsloth"

    huihui = load_yaml_model(
        CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml", ModelConfig
    )
    assert huihui.repo_id == "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
    assert huihui.revision_verified is False
    assert huihui.backend == "unsloth"

    # Hardware profiles
    g4 = load_yaml_model(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml", HardwareConfig)
    h100 = load_yaml_model(
        CONFIGS_DIR / "hardware" / "h100_80gb_bf16.yaml", HardwareConfig
    )
    a100_80 = load_yaml_model(
        CONFIGS_DIR / "hardware" / "a100_80gb_bf16.yaml", HardwareConfig
    )
    a100_40 = load_yaml_model(
        CONFIGS_DIR / "hardware" / "a100_40gb_qlora.yaml", HardwareConfig
    )
    assert g4.precision == "bf16" and g4.experimental is False
    assert h100.precision == "bf16" and h100.experimental is False
    assert a100_80.precision == "bf16" and a100_80.experimental is False
    assert a100_40.precision == "4bit" and a100_40.experimental is True

    # Storage
    storage = load_yaml_model(
        CONFIGS_DIR / "storage" / "drive_primary.yaml", StorageConfig
    )
    assert storage.drive_root == "/content/drive/MyDrive/AIInfra"
    assert storage.temp_work_root == "/content/work"
    assert storage.min_drive_free_gb > 0
    assert storage.hf_publish.enabled is False

    # Data configs
    sft_v1_mix = load_yaml_model(
        CONFIGS_DIR / "data" / "sft_v1_mix.yaml", DataMixConfig
    )
    assert sft_v1_mix.min_thinking_ratio == pytest.approx(0.70)
    assert sft_v1_mix.overlength_drop_warn_threshold == pytest.approx(0.30)
    assert len(sft_v1_mix.sources) >= 4
    assert {s.domain for s in sft_v1_mix.sources} == {
        "security_code",
        "coding",
        "agent_tool",
        "reasoning_anchor",
    }

    sft_short_data = load_yaml_model(
        CONFIGS_DIR / "data" / "sft_short_compare.yaml", DataMixConfig
    )
    assert sft_short_data.min_thinking_ratio == pytest.approx(0.70)
    assert sft_short_data.overlength_drop_warn_threshold == pytest.approx(0.30)
    assert len(sft_short_data.sources) >= 1

    smoke_local = load_yaml_model(
        CONFIGS_DIR / "data" / "smoke_local.yaml", DataMixConfig
    )
    assert smoke_local.min_thinking_ratio == pytest.approx(0.70)
    assert smoke_local.overlength_drop_warn_threshold == pytest.approx(0.30)
    assert len(smoke_local.sources) >= 1

    # Stage configs
    sft_smoke = load_yaml_model(
        CONFIGS_DIR / "stages" / "sft_smoke.yaml", StageConfig
    )
    assert sft_smoke.stage == "sft"
    assert sft_smoke.max_seq_length == 4096
    assert sft_smoke.per_device_train_batch_size == 1
    assert sft_smoke.save_only_model is False

    sft_short_stage = load_yaml_model(
        CONFIGS_DIR / "stages" / "sft_short_compare.yaml", StageConfig
    )
    assert sft_short_stage.stage == "sft"
    assert sft_short_stage.save_only_model is False
    assert sft_short_stage.short_compare_rules is not None
    assert sft_short_stage.short_compare_rules.max_train_samples > 0
    assert sft_short_stage.short_compare_rules.max_token_budget > 0
    assert sft_short_stage.short_compare_rules.max_eval_new_tokens > 0
    assert sft_short_stage.short_compare_rules.identical_eval_suite
    assert sum(sft_short_stage.short_compare_rules.weights.values()) == pytest.approx(1.0)

    sft_v1_stage = load_yaml_model(
        CONFIGS_DIR / "stages" / "sft_v1.yaml", StageConfig
    )
    assert sft_v1_stage.stage == "sft"
    assert sft_v1_stage.max_seq_length == 8192
    assert sft_v1_stage.save_only_model is False

    dpo_stage = load_yaml_model(
        CONFIGS_DIR / "stages" / "dpo_optional.yaml", StageConfig
    )
    assert dpo_stage.stage == "dpo"
    assert dpo_stage.enabled is False
    assert dpo_stage.save_only_model is False

    grpo_stage = load_yaml_model(
        CONFIGS_DIR / "stages" / "grpo_optional.yaml", StageConfig
    )
    assert grpo_stage.stage == "grpo"
    assert grpo_stage.enabled is False
    assert grpo_stage.save_only_model is False

    # Eval & GGUF profiles
    eval_v1 = load_yaml_model(CONFIGS_DIR / "eval" / "eval_v1.yaml", EvalConfig)
    assert eval_v1.judge.enabled is False
    assert eval_v1.run_mock_format_checks is True
    assert eval_v1.run_refusal_checks is True

    gguf_profiles = load_yaml_model(
        CONFIGS_DIR / "eval" / "local_gguf_profiles.yaml", LocalGgufProfilesConfig
    )
    assert gguf_profiles.default_text_only.load_mmproj is False
    assert gguf_profiles.optional_vision.load_mmproj is True

    # Export
    export_v1 = load_yaml_model(
        CONFIGS_DIR / "export" / "export_v1.yaml", ExportConfig
    )
    assert export_v1.preserve_vision_in_merged is True
    assert export_v1.export_mmproj is True
    assert export_v1.gguf_quants == ["Q4_K_M", "IQ3_M"]
    assert export_v1.cleanup_intermediates is True

    # Colab pins
    colab_pins = load_yaml_model(
        CONFIGS_DIR / "env" / "colab_train_pins.yaml", ColabTrainPinsConfig
    )
    for required_pkg in [
        "unsloth",
        "unsloth_zoo",
        "transformers",
        "trl",
        "peft",
        "accelerate",
        "datasets",
        "torch",
    ]:
        assert required_pkg in colab_pins.packages
        assert colab_pins.packages[required_pkg].strip()

    # Full RunConfig loader
    full_run = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "sft_v1_mix.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_v1.yaml",
        eval_path=CONFIGS_DIR / "eval" / "eval_v1.yaml",
        export_path=CONFIGS_DIR / "export" / "export_v1.yaml",
    )
    assert isinstance(full_run, RunConfig)
    assert full_run.eval is not None and full_run.eval.judge.enabled is False
    assert full_run.export is not None and full_run.export.export_mmproj is True

    minimal_run = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    assert minimal_run.eval is None
    assert minimal_run.export is None

    tested_yamls = {
        CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml",
        CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        CONFIGS_DIR / "hardware" / "h100_80gb_bf16.yaml",
        CONFIGS_DIR / "hardware" / "a100_80gb_bf16.yaml",
        CONFIGS_DIR / "hardware" / "a100_40gb_qlora.yaml",
        CONFIGS_DIR / "storage" / "drive_primary.yaml",
        CONFIGS_DIR / "data" / "sft_v1_mix.yaml",
        CONFIGS_DIR / "data" / "sft_short_compare.yaml",
        CONFIGS_DIR / "data" / "smoke_local.yaml",
        CONFIGS_DIR / "stages" / "sft_smoke.yaml",
        CONFIGS_DIR / "stages" / "sft_short_compare.yaml",
        CONFIGS_DIR / "stages" / "sft_v1.yaml",
        CONFIGS_DIR / "stages" / "dpo_optional.yaml",
        CONFIGS_DIR / "stages" / "grpo_optional.yaml",
        CONFIGS_DIR / "eval" / "eval_v1.yaml",
        CONFIGS_DIR / "eval" / "local_gguf_profiles.yaml",
        CONFIGS_DIR / "export" / "export_v1.yaml",
        CONFIGS_DIR / "env" / "colab_train_pins.yaml",
    }
    assert set(CONFIGS_DIR.rglob("*.yaml")) == tested_yamls


def test_schema_boundary_validations() -> None:
    with pytest.raises(ValidationError):
        DataMixConfig(val_ratio=0.6, test_ratio=0.4)

    with pytest.raises(ValidationError):
        StageConfig(stage="sft", max_steps=0)

    with pytest.raises(ValidationError):
        ExportConfig(gguf_quants=[])

    with pytest.raises(ValidationError):
        ColabTrainPinsConfig(python_version="3.12", packages={"unsloth": "  "})


@pytest.mark.parametrize("bad_float", [float("inf"), float("-inf"), float("nan")])
def test_strict_model_rejects_non_finite_floats(bad_float: float) -> None:
    with pytest.raises(ValidationError):
        JudgeConfig(
            enabled=True,
            provider="openai",
            model="gpt-5-mini",
            max_budget_usd=bad_float,
        )

    with pytest.raises(ValidationError):
        ShortCompareRules(
            identical_eval_suite="configs/eval/eval_v1.yaml",
            max_train_samples=1500,
            max_token_budget=2_000_000,
            max_eval_new_tokens=1024,
            seed=42,
            weights={"security_code": bad_float},
        )
