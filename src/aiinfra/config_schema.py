"""Strict Pydantic v2 configuration schemas and YAML loaders for aiinfra."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IMMUTABLE_SHA_RE = r"^[0-9a-f]{7,40}$"
FULL_COMMIT_SHA_RE = r"^[0-9a-f]{40}$"
_IMMUTABLE_SHA_PATTERN = re.compile(IMMUTABLE_SHA_RE)
_FULL_COMMIT_SHA_PATTERN = re.compile(FULL_COMMIT_SHA_RE)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

T = TypeVar("T", bound=BaseModel)


class UnverifiedConfigError(ValueError):
    """Raised when a live run or HF download uses unverified, abbreviated, or placeholder SHAs."""


def _is_repeated_char_placeholder(value: str) -> bool:
    return bool(value) and len(set(value)) == 1


def _require_non_empty(value: str, field_name: str) -> str:
    """Reject empty or whitespace-only strings."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_immutable_sha(value: str, field_name: str = "revision") -> str:
    """Enforce immutable lowercase hex commit SHAs (rejecting mutable refs)."""
    if not isinstance(value, str) or _IMMUTABLE_SHA_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must be an immutable lowercase hex commit SHA matching "
            f"{IMMUTABLE_SHA_RE}; mutable refs like main/master/HEAD/latest are forbidden"
        )
    return value


def _validate_sha256_hex(value: str, field_name: str = "template_sha256") -> str:
    """Enforce a 64-character lowercase hex SHA-256 digest."""
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a 64-char lowercase hex SHA-256 digest")
    return value


class _StrictModel(BaseModel):
    """Base schema rejecting unknown YAML/config keys and non-finite floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModelConfig(_StrictModel):
    """Model identity, immutable revision pin, and pinned chat template metadata."""

    name: str
    repo_id: str
    revision: str
    revision_verified: bool = False
    template_source: str
    template_sha256: str
    template_sha256_verified: bool = False
    backend: Literal["unsloth", "hf"] = "unsloth"

    @field_validator("name", "repo_id", "template_source")
    @classmethod
    def _non_empty_strings(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @field_validator("revision")
    @classmethod
    def _immutable_revision(cls, value: str) -> str:
        return _validate_immutable_sha(value, "revision")

    @field_validator("template_sha256")
    @classmethod
    def _valid_template_sha256(cls, value: str) -> str:
        return _validate_sha256_hex(value, "template_sha256")


class HardwareConfig(_StrictModel):
    """Colab/local GPU hardware requirements and precision profile."""

    name: str
    gpu_type: str
    precision: Literal["bf16", "4bit"]
    min_vram_gb: float = Field(..., gt=0.0)
    min_host_ram_gb: float = Field(..., gt=0.0)
    min_temp_disk_gb: float = Field(..., gt=0.0)
    experimental: bool = False
    max_seq_length_cap: int = Field(default=16384, gt=0)

    @field_validator("name", "gpu_type")
    @classmethod
    def _non_empty_strings(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class HfPublishConfig(_StrictModel):
    """Optional Hugging Face Hub publish settings (disabled by default)."""

    enabled: bool = False
    repo_id: str | None = None
    private: bool = True

    @model_validator(mode="after")
    def _validate_repo_if_enabled(self) -> HfPublishConfig:
        if self.enabled:
            if self.repo_id is None:
                raise ValueError("repo_id is required when hf_publish.enabled=True")
            _require_non_empty(self.repo_id, "repo_id")
        return self


class StorageConfig(_StrictModel):
    """Primary Google Drive persistence and Colab temp working directory settings."""

    drive_root: str = "/content/drive/MyDrive/AIInfra"
    temp_work_root: str = "/content/work"
    min_drive_free_gb: float = Field(default=100.0, gt=0.0)
    hf_publish: HfPublishConfig = Field(default_factory=HfPublishConfig)

    @field_validator("drive_root", "temp_work_root")
    @classmethod
    def _non_empty_paths(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)


class DataSourceSpec(_StrictModel):
    """Declarative dataset source with immutable commit SHA and grouping key."""

    name: str
    repo_id: str
    revision: str
    revision_verified: bool = False
    config_name: str | None = None
    split: str = "train"
    domain: Literal["security_code", "coding", "agent_tool", "reasoning_anchor"]
    usage: Literal["train", "val", "formal_eval"] = "train"
    group_key: str = "group_id"
    field_mapping: dict[str, str] = Field(default_factory=dict)
    weight: float = Field(default=1.0, gt=0.0)
    max_samples: int | None = Field(default=None, gt=0)

    @field_validator("name", "repo_id", "split", "group_key")
    @classmethod
    def _non_empty_strings(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @field_validator("config_name")
    @classmethod
    def _non_empty_optional_config_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "config_name")

    @field_validator("revision")
    @classmethod
    def _immutable_revision(cls, value: str) -> str:
        return _validate_immutable_sha(value, "revision")


class DataMixConfig(_StrictModel):
    """Dataset mixture, thinking ratio gate, split ratios, and drop warning thresholds."""

    name: str = "default"
    sources: list[DataSourceSpec] = Field(default_factory=list)
    min_thinking_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    overlength_drop_warn_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    seed: int = 42

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")

    @model_validator(mode="after")
    def _validate_split_sum(self) -> DataMixConfig:
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError("val_ratio + test_ratio must be strictly less than 1.0")
        return self


class ShortCompareRules(_StrictModel):
    """Fair comparison rules shared identically across Official vs. Huihui candidates."""

    identical_eval_suite: str
    max_train_samples: int = Field(..., gt=0)
    max_token_budget: int = Field(..., gt=0)
    max_eval_new_tokens: int = Field(..., gt=0)
    seed: int
    weights: dict[str, float]

    @field_validator("identical_eval_suite")
    @classmethod
    def _non_empty_suite(cls, value: str) -> str:
        return _require_non_empty(value, "identical_eval_suite")

    @field_validator("weights")
    @classmethod
    def _valid_weights(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("weights must not be empty")
        total = 0.0
        for key, weight in value.items():
            _require_non_empty(key, "weights key")
            if weight < 0.0:
                raise ValueError(f"weight for {key!r} must be >= 0.0")
            total += weight
        if total <= 0.0:
            raise ValueError("sum of weights must be > 0.0")
        return value


class StageConfig(_StrictModel):
    """Training stage hyperparameters and checkpointing guarantees."""

    stage: Literal["sft", "dpo", "grpo"]
    enabled: bool = True
    run_name: str = "default"
    max_seq_length: int = Field(default=4096, gt=0)
    per_device_train_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=4, gt=0)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    num_train_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int = Field(default=-1, ge=-1)
    save_steps: int = Field(default=50, gt=0)
    save_only_model: bool = False
    lora_r: int = Field(default=32, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    short_compare_rules: ShortCompareRules | None = None

    @field_validator("run_name")
    @classmethod
    def _non_empty_run_name(cls, value: str) -> str:
        return _require_non_empty(value, "run_name")

    @model_validator(mode="after")
    def _forbid_save_only_model_on_sft(self) -> StageConfig:
        if self.stage == "sft" and self.save_only_model:
            raise ValueError(
                "stage='sft' forbids save_only_model=True; full trainer state must be saved"
            )
        if self.max_steps == 0:
            raise ValueError("max_steps must be -1 (epoch-driven) or a positive integer")
        return self


class JudgeConfig(_StrictModel):
    """Gated external LLM-as-a-Judge configuration (never auto-enabled from env vars)."""

    enabled: bool = False
    provider: str | None = None
    model: str | None = None
    max_budget_usd: float = Field(default=0.0, ge=0.0)
    api_key_env: str = "OPENAI_API_KEY"

    @model_validator(mode="after")
    def _validate_explicit_enablement(self) -> JudgeConfig:
        # Deliberately never inspect os.environ here; enabling requires explicit config.
        if not self.enabled:
            return self
        if self.provider is None or not self.provider.strip():
            raise ValueError("judge.provider must be non-empty when judge.enabled=True")
        if self.model is None or not self.model.strip():
            raise ValueError("judge.model must be non-empty when judge.enabled=True")
        if self.max_budget_usd <= 0.0:
            raise ValueError("judge.max_budget_usd must be > 0 when judge.enabled=True")
        _require_non_empty(self.api_key_env, "api_key_env")
        return self


class EvalConfig(_StrictModel):
    """Three-tier evaluation suite configuration."""

    name: str = "eval_v1"
    seed: int = 42
    max_new_tokens: int = Field(default=1024, gt=0)
    run_mock_format_checks: bool = True
    run_real_tool_tasks: bool = False
    run_formal_benchmarks: bool = False
    run_refusal_checks: bool = True
    run_vision_regression: bool = False
    judge: JudgeConfig = Field(default_factory=JudgeConfig)

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")


class LocalGgufProfile(_StrictModel):
    """Local llama.cpp server launch profile."""

    name: str
    load_mmproj: bool = False
    n_gpu_layers: int = Field(default=35, ge=-1)
    ctx_size: int = Field(default=8192, gt=0)
    threads: int = Field(default=8, gt=0)

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")


class LocalGgufProfilesConfig(_StrictModel):
    """Dual local GGUF launch profiles (default text-only vs. optional vision)."""

    default_text_only: LocalGgufProfile
    optional_vision: LocalGgufProfile


class ExportConfig(_StrictModel):
    """Multimodal BF16 merge, GGUF/mmproj export, and staged disk/RAM estimates."""

    preserve_vision_in_merged: bool = True
    export_mmproj: bool = True
    gguf_quants: list[str] = Field(default_factory=lambda: ["Q4_K_M", "IQ3_M"])
    cleanup_intermediates: bool = True
    min_host_ram_gb: float = Field(default=96.0, gt=0.0)
    base_cache_gb: float = Field(default=54.0, ge=0.0)
    merged_bf16_gb: float = Field(default=54.0, ge=0.0)
    f16_gguf_gb: float = Field(default=54.0, ge=0.0)
    quant_gb_each: float = Field(default=16.0, ge=0.0)
    mmproj_gb: float = Field(default=2.0, ge=0.0)

    @field_validator("gguf_quants")
    @classmethod
    def _non_empty_quants(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("gguf_quants must contain at least one quantization profile")
        return [_require_non_empty(q, "gguf_quants item") for q in value]


class ColabTrainPinsConfig(_StrictModel):
    """Pinned Colab CUDA dependency specifications kept separate from local uv.lock."""

    python_version: str
    packages: dict[str, str]

    @field_validator("python_version")
    @classmethod
    def _non_empty_python_version(cls, value: str) -> str:
        return _require_non_empty(value, "python_version")

    @field_validator("packages")
    @classmethod
    def _valid_packages(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("packages must not be empty")
        for pkg, spec in value.items():
            _require_non_empty(pkg, "package name")
            _require_non_empty(spec, f"package pin for {pkg}")
        return value


class RunConfig(_StrictModel):
    """Resolved composite configuration for a training/eval/export run."""

    model: ModelConfig
    hardware: HardwareConfig
    storage: StorageConfig
    data: DataMixConfig
    stage: StageConfig
    eval: EvalConfig | None = None
    export: ExportConfig | None = None


def load_yaml_model(path: Path, model_cls: type[T]) -> T:
    """Load a YAML file and validate it strictly into `model_cls`."""
    yaml_path = Path(path)
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}"
        )
    return model_cls.model_validate(raw)


def load_run_config(
    model_path: Path,
    hardware_path: Path,
    storage_path: Path,
    data_path: Path,
    stage_path: Path,
    eval_path: Path | None = None,
    export_path: Path | None = None,
) -> RunConfig:
    """Load and validate all YAML files composing a RunConfig."""
    return RunConfig(
        model=load_yaml_model(model_path, ModelConfig),
        hardware=load_yaml_model(hardware_path, HardwareConfig),
        storage=load_yaml_model(storage_path, StorageConfig),
        data=load_yaml_model(data_path, DataMixConfig),
        stage=load_yaml_model(stage_path, StageConfig),
        eval=load_yaml_model(eval_path, EvalConfig) if eval_path is not None else None,
        export=(
            load_yaml_model(export_path, ExportConfig)
            if export_path is not None
            else None
        ),
    )


def _collect_source_verification_errors(source: DataSourceSpec) -> list[str]:
    if source.repo_id.startswith("local/"):
        return []
    errors: list[str] = []
    if _FULL_COMMIT_SHA_PATTERN.fullmatch(source.revision) is None:
        errors.append(
            f"dataset {source.name!r} ({source.repo_id}) revision {source.revision!r} must be a full 40-char lowercase hex SHA"
        )
    elif _is_repeated_char_placeholder(source.revision):
        errors.append(
            f"dataset {source.name!r} ({source.repo_id}) revision {source.revision!r} is a repeated-character placeholder SHA"
        )
    if source.revision_verified is not True:
        errors.append(
            f"dataset {source.name!r} ({source.repo_id}) has revision_verified={source.revision_verified!r} (must be True)"
        )
    return errors


def assert_source_verified_for_live_download(source: DataSourceSpec) -> None:
    """Reject unverified, abbreviated, or placeholder revisions on non-local dataset sources."""
    errors = _collect_source_verification_errors(source)
    if errors:
        raise UnverifiedConfigError(
            "Refusing live dataset download with unverified config: " + "; ".join(errors)
        )


def assert_verified_for_live_run(
    run_cfg: RunConfig,
    *,
    check_model: bool = True,
    check_data: bool = True,
) -> None:
    """Block live GPU/download execution if model or non-local data pins are unverified/placeholder."""
    errors: list[str] = []

    if check_model:
        model = run_cfg.model
        if _FULL_COMMIT_SHA_PATTERN.fullmatch(model.revision) is None:
            errors.append(
                f"model {model.name!r} ({model.repo_id}) revision {model.revision!r} must be a full 40-char lowercase hex SHA"
            )
        elif _is_repeated_char_placeholder(model.revision):
            errors.append(
                f"model {model.name!r} ({model.repo_id}) revision {model.revision!r} is a repeated-character placeholder SHA"
            )
        if model.revision_verified is not True:
            errors.append(
                f"model {model.name!r} ({model.repo_id}) has revision_verified={model.revision_verified!r} (must be True)"
            )
        if _SHA256_PATTERN.fullmatch(model.template_sha256) is None or _is_repeated_char_placeholder(
            model.template_sha256
        ):
            errors.append(
                f"model {model.name!r} ({model.repo_id}) template_sha256 {model.template_sha256!r} is a placeholder or invalid digest"
            )
        if model.template_sha256_verified is not True:
            errors.append(
                f"model {model.name!r} ({model.repo_id}) has template_sha256_verified={model.template_sha256_verified!r} (must be True)"
            )

    if check_data:
        for source in run_cfg.data.sources:
            errors.extend(_collect_source_verification_errors(source))

    if errors:
        raise UnverifiedConfigError(
            "Refusing live run with unverified/placeholder configuration: " + "; ".join(errors)
        )
