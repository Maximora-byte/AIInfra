from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from aiinfra.config_schema import (
    FULL_COMMIT_SHA_RE,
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
    UnverifiedConfigError,
    assert_source_verified_for_live_download,
    assert_verified_for_live_run,
    load_run_config,
    load_yaml_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"

VERIFIED_OFFICIAL_SHA = "f8da4afee6ecfe80f98795d2685d1569a5a74a57"
VERIFIED_HUIHUI_SHA = "739e3c5b89849f6c238ce1e5b70008612ae42cdd"
VERIFIED_TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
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
    assert official.template_sha256 == VERIFIED_TEMPLATE_SHA256
    assert official.template_sha256_verified is True
    assert official.backend == "unsloth"

    huihui = load_yaml_model(
        CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml", ModelConfig
    )
    assert huihui.repo_id == "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
    assert huihui.revision == VERIFIED_HUIHUI_SHA
    assert huihui.revision_verified is True
    assert huihui.template_sha256 == VERIFIED_TEMPLATE_SHA256
    assert huihui.template_sha256_verified is True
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
    assert [s.repo_id for s in sft_v1_mix.sources] == [
        "trendmicro-ailab/Primus-Reasoning",
        "SWE-bench/SWE-smith-trajectories",
        "Agent-Ark/Toucan-1.5M",
        "open-thoughts/OpenThoughts-114k",
    ]
    assert all(s.revision_verified is True and len(s.revision) == 40 for s in sft_v1_mix.sources)
    assert [(s.name, s.config_name, s.split, s.group_key, s.field_mapping) for s in sft_v1_mix.sources] == [
        ("primus_reasoning", None, "train", "prompt_id", {"messages": "messages"}),
        ("swe_smith_trajectories", None, "tool", "instance_id", {"messages": "messages"}),
        ("toucan_1_5m", "SFT", "train", "uuid", {"messages": "messages", "tools": "tools"}),
        ("openthoughts_114k", "default", "train", "problem_id", {"messages": "conversations"}),
    ]
    assert [(s.name, s.max_samples) for s in sft_v1_mix.sources] == [
        ("primus_reasoning", 20000),
        ("swe_smith_trajectories", 10000),
        ("toucan_1_5m", 8000),
        ("openthoughts_114k", 25000),
    ]

    sft_short_data = load_yaml_model(
        CONFIGS_DIR / "data" / "sft_short_compare.yaml", DataMixConfig
    )
    assert sft_short_data.min_thinking_ratio == pytest.approx(0.70)
    assert sft_short_data.overlength_drop_warn_threshold == pytest.approx(0.30)
    assert len(sft_short_data.sources) >= 4
    assert [s.repo_id for s in sft_short_data.sources] == [
        "trendmicro-ailab/Primus-Reasoning",
        "SWE-bench/SWE-smith-trajectories",
        "Agent-Ark/Toucan-1.5M",
        "open-thoughts/OpenThoughts-114k",
    ]
    assert all(s.revision_verified is True and len(s.revision) == 40 for s in sft_short_data.sources)
    assert [(s.name, s.config_name, s.split, s.group_key, s.field_mapping) for s in sft_short_data.sources] == [
        ("primus_reasoning", None, "train", "prompt_id", {"messages": "messages"}),
        ("swe_smith_trajectories", None, "tool", "instance_id", {"messages": "messages"}),
        ("toucan_1_5m", "SFT", "train", "uuid", {"messages": "messages", "tools": "tools"}),
        ("openthoughts_114k", "default", "train", "problem_id", {"messages": "conversations"}),
    ]
    assert [(s.name, s.max_samples) for s in sft_short_data.sources] == [
        ("primus_reasoning", 500),
        ("swe_smith_trajectories", 300),
        ("toucan_1_5m", 300),
        ("openthoughts_114k", 500),
    ]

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

    with pytest.raises(ValidationError):
        DataSourceSpec(
            name="bad-split",
            repo_id="org/dataset",
            revision="f8da4af",
            domain="coding",
            split="  ",
        )

    with pytest.raises(ValidationError):
        DataSourceSpec(
            name="bad-config-name",
            repo_id="org/dataset",
            revision="f8da4af",
            domain="coding",
            config_name="",
        )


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


def test_assert_verified_for_live_run_rejects_unverified_abbreviated_and_placeholder_revisions() -> None:
    assert FULL_COMMIT_SHA_RE == r"^[0-9a-f]{40}$"
    assert issubclass(UnverifiedConfigError, ValueError)

    base_run = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "sft_v1_mix.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_v1.yaml",
    )
    assert_verified_for_live_run(base_run)

    huihui_run = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "sft_short_compare.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_short_compare.yaml",
    )
    assert_verified_for_live_run(huihui_run)

    # Model rejections: abbreviated 7-char SHA, repeated-char placeholder, revision_verified=False,
    # template_sha256_verified=False, repeated-char placeholder template_sha256.
    bad_models = [
        base_run.model.model_copy(update={"revision": "f8da4af"}),
        base_run.model.model_copy(update={"revision": "1" * 40}),
        base_run.model.model_copy(update={"revision": "0" * 40}),
        base_run.model.model_copy(update={"revision": "a" * 40}),
        base_run.model.model_copy(update={"revision_verified": False}),
        base_run.model.model_copy(update={"template_sha256_verified": False}),
        base_run.model.model_copy(update={"template_sha256": "1" * 64}),
        base_run.model.model_copy(update={"template_sha256": "0" * 64}),
    ]
    for bad_model in bad_models:
        bad_run = base_run.model_copy(update={"model": bad_model})
        with pytest.raises(UnverifiedConfigError):
            assert_verified_for_live_run(bad_run, check_model=True, check_data=False)

    # Bypassing model checks succeeds if data is verified.
    assert_verified_for_live_run(
        base_run.model_copy(update={"model": bad_models[0]}),
        check_model=False,
        check_data=True,
    )

    # Dataset source rejections for non-local/* sources
    valid_remote_src = DataSourceSpec(
        name="swe_smith_trajectories",
        repo_id="SWE-bench/SWE-smith-trajectories",
        revision="08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
        revision_verified=True,
        domain="coding",
    )
    assert_source_verified_for_live_download(valid_remote_src)

    for bad_src in [
        valid_remote_src.model_copy(update={"revision": "08e109b"}),
        valid_remote_src.model_copy(update={"revision": "1" * 40}),
        valid_remote_src.model_copy(update={"revision": "0" * 40}),
        valid_remote_src.model_copy(update={"revision": "a" * 40}),
        valid_remote_src.model_copy(update={"revision_verified": False}),
    ]:
        with pytest.raises(UnverifiedConfigError):
            assert_source_verified_for_live_download(bad_src)
        bad_data_run = base_run.model_copy(
            update={"data": base_run.data.model_copy(update={"sources": [bad_src]})}
        )
        with pytest.raises(UnverifiedConfigError):
            assert_verified_for_live_run(bad_data_run, check_model=False, check_data=True)

    # local/* sources remain allowed even with revision_verified=False or synthetic hashes.
    smoke_run = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    assert_verified_for_live_run(smoke_run, check_model=True, check_data=True)
    local_synthetic = DataSourceSpec(
        name="local_test",
        repo_id="local/synthetic-smoke",
        revision="1" * 40,
        revision_verified=False,
        domain="coding",
    )
    assert_source_verified_for_live_download(local_synthetic)


def test_verification_record_matches_shipped_configs() -> None:
    record_path = REPO_ROOT / "docs" / "superpowers" / "verification" / "2026-11-30-hf-revisions-verified.json"
    assert record_path.is_file()
    record = json.loads(record_path.read_text(encoding="utf-8"))

    for model_file in ("qwen38_27b_official.yaml", "qwen38_27b_huihui.yaml"):
        model_cfg = load_yaml_model(CONFIGS_DIR / "models" / model_file, ModelConfig)
        rec = record["models"][model_cfg.repo_id]
        assert rec["verified_revision"] == model_cfg.revision
        assert rec["template_sha256"] == model_cfg.template_sha256
        assert rec["template_bytes"] == 8952
        assert rec["has_function_tag"] is True
        assert rec["has_reasoning_content"] is True
        assert model_cfg.revision_verified is True
        assert model_cfg.template_sha256_verified is True

    for data_file in ("sft_v1_mix.yaml", "sft_short_compare.yaml"):
        data_cfg = load_yaml_model(CONFIGS_DIR / "data" / data_file, DataMixConfig)
        for src in data_cfg.sources:
            rec = record["datasets"]["enabled_v1"][src.repo_id]
            assert rec["revision"] == src.revision
            assert src.revision_verified is True

    assert set(record["datasets"]["reference"].keys()) == {
        "trendmicro-ailab/Primus-Instruct",
        "collinear-ai/cwe-bench",
        "SWE-bench/SWE-smith",
        "nvidia/OpenCodeReasoning-2",
    }
    for ref in record["datasets"]["reference"].values():
        assert len(ref["revision"]) == 40

    pins_cfg = load_yaml_model(CONFIGS_DIR / "env" / "colab_train_pins.yaml", ColabTrainPinsConfig)
    pin_records = record["colab_train_pins"]["packages"]
    assert set(pin_records.keys()) == set(pins_cfg.packages.keys())
    assert len(pin_records) == 12
    for pkg, spec in pins_cfg.packages.items():
        assert pin_records[pkg]["spec"] == spec
        assert pin_records[pkg]["pypi_verified"] is True
