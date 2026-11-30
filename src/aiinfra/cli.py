"""Unified `aiinfra` CLI wiring config preflight, data prep, training, Drive sync/restore, eval, export, and Colab."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import typer

from aiinfra.colab_runners.cli_launcher import (
    DEFAULT_MAX_RETRIES,
    build_colab_cli_commands,
    build_remote_exec_stdin,
)
from aiinfra.colab_runners.drive_sync import (
    LATEST_VERIFIED_FILENAME,
    CheckpointVerificationError,
    _verify_drive_snapshot,
    resolve_and_verify_checkpoint,
    sync_checkpoint_to_drive,
)
from aiinfra.colab_runners.hardware import (
    HardwareMismatchError,
    probe_hardware,
    validate_hardware_against_profile,
)
from aiinfra.colab_runners.notebook_gen import (
    build_colab_notebook_dict,
    generate_colab_notebook,
)
from aiinfra.config_schema import (
    FULL_COMMIT_SHA_RE,
    IMMUTABLE_SHA_RE,
    ColabTrainPinsConfig,
    DataMixConfig,
    EvalConfig,
    ExportConfig,
    HardwareConfig,
    LocalGgufProfilesConfig,
    ModelConfig,
    RunConfig,
    StageConfig,
    StorageConfig,
    UnverifiedConfigError,
    assert_source_verified_for_live_download,
    assert_verified_for_live_run,
    load_run_config,
    load_yaml_model,
)
from aiinfra.data_pipeline.loaders import generate_local_smoke_samples, load_source_samples
from aiinfra.data_pipeline.processor import build_datasets, check_split_leakage
from aiinfra.data_pipeline.schema import CanonicalSample
from aiinfra.evaluation.agent_loop import load_real_tool_tasks
from aiinfra.evaluation.compare import (
    ModelEvalSnapshot,
    compute_max_single_step_tokens,
    select_winning_base,
)
from aiinfra.evaluation.model_client import OpenAICompatibleAgentClient
from aiinfra.evaluation.runner import EvalReport, run_evaluation_suite
from aiinfra.evaluation.sandbox import DockerSandboxExecutor
from aiinfra.export.gguf import UnsupportedExportError, export_gguf_and_mmproj
from aiinfra.export.merger import (
    MERGED_MANIFEST_FILENAME,
    MergedWeightVerification,
    MergeVerificationError,
    build_directory_integrity_manifest,
    merge_lora_preserving_multimodal,
    verify_directory_integrity_manifest,
    verify_merged_manifest_file,
    verify_merged_multimodal_dir,
    write_directory_integrity_manifest,
)
from aiinfra.export.preflight import (
    ResourcePreflightError,
    check_export_resources,
    compute_staged_export_requirements,
)
from aiinfra.templates.collator import PreTokenizedSFTCollator
from aiinfra.templates.qwen38 import (
    OfflineQwen38Processor,
    OfflineQwen38Tokenizer,
    TokenizedExample,
    canonical_to_qwen38_messages,
    extract_text_tokenizer,
    render_qwen38_text,
    tokenize_sample_with_labels,
)
from aiinfra.templates.validator import validate_sample_template
from aiinfra.training.backends import (
    ATTENTION_PROJECTION_NAMES,
    DELTANET_PROJECTION_NAMES,
    MLP_PROJECTION_NAMES,
    TrainableParamReport,
    TrainingBackend,
    build_language_lora_target_regex,
    discover_language_lora_targets,
    get_backend,
    verify_trainable_parameters,
)
from aiinfra.training.dpo import run_dpo
from aiinfra.training.grpo import run_grpo
from aiinfra.training.manifest import RunManifest
from aiinfra.training.sft import (
    _verify_checkpoint_files_present,
    run_cpu_micro_sft,
    run_sft,
)

app = typer.Typer(
    name="aiinfra",
    no_args_is_help=True,
    add_completion=False,
    help="Qwen3.8-27B training, evaluation, Drive checkpointing, and multimodal export CLI.",
)
logger = logging.getLogger(__name__)

_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")

_DEFAULT_MODEL = Path("configs/models/qwen38_27b_official.yaml")
_DEFAULT_HARDWARE = Path("configs/hardware/g4_96gb_bf16.yaml")
_DEFAULT_STORAGE = Path("configs/storage/drive_primary.yaml")
_DEFAULT_DATA = Path("configs/data/smoke_local.yaml")
_DEFAULT_STAGE = Path("configs/stages/sft_smoke.yaml")
_DEFAULT_EVAL = Path("configs/eval/eval_v1.yaml")
_DEFAULT_EXPORT = Path("configs/export/export_v1.yaml")


def _default_repo_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs").is_dir() and (candidate / "src").is_dir():
        return candidate
    return Path.cwd()


def _resolve_repo_path(path: Path) -> Path:
    if path.exists() or path.is_absolute():
        return path
    candidate = _default_repo_root() / path
    if candidate.exists():
        return candidate
    return path


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compute_config_sha256(config: RunConfig) -> str:
    core_cfg = config.model_copy(update={"eval": None, "export": None})
    return _canonical_json_sha256(core_cfg.model_dump(mode="json"))


def _sha256_file_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _bind_template_sha256(payload: Mapping[str, Any], template_sha256: str) -> str:
    return _canonical_json_sha256(
        {
            **payload,
            "template_sha256": template_sha256,
        }
    )


def _compute_train_jsonl_composite_sha256(
    train_jsonl_path: Path,
    template_sha256: str,
) -> str:
    return _bind_template_sha256(
        {"train_jsonl_sha256": _sha256_file_bytes(train_jsonl_path)},
        template_sha256,
    )


def _resolve_dataset_sha256(
    config: RunConfig,
    dataset_manifest_path: Path | None = None,
    explicit_sha256: str | None = None,
    *,
    data_dir: Path | None = None,
    work_dir: Path | None = None,
) -> str:
    if explicit_sha256 is not None:
        cleaned = explicit_sha256.strip()
        if not cleaned:
            raise ValueError("--dataset-sha256 must not be empty")
        return cleaned

    template_sha256 = config.model.template_sha256

    if data_dir is not None:
        resolved_data_dir = _resolve_repo_path(data_dir)
        train_jsonl = resolved_data_dir / "train.jsonl"
        if not train_jsonl.is_file():
            raise FileNotFoundError(f"Prepared training data not found: {train_jsonl}")
        return _compute_train_jsonl_composite_sha256(train_jsonl, template_sha256)

    if dataset_manifest_path is not None:
        resolved = _resolve_repo_path(dataset_manifest_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {resolved}")
        sibling_train = resolved.parent / "train.jsonl"
        if sibling_train.is_file():
            return _compute_train_jsonl_composite_sha256(sibling_train, template_sha256)
        try:
            manifest_obj = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest_obj = None
        if isinstance(manifest_obj, dict):
            split_sha = manifest_obj.get("split_sha256")
            if isinstance(split_sha, dict) and isinstance(split_sha.get("train"), str):
                return _bind_template_sha256(
                    {"train_jsonl_sha256": split_sha["train"]},
                    template_sha256,
                )
        return _bind_template_sha256(
            {"dataset_manifest_sha256": _sha256_file_bytes(resolved)},
            template_sha256,
        )

    if work_dir is not None:
        resolved_work = _resolve_repo_path(work_dir)
        prepared_train = resolved_work / "prepared_data" / "train.jsonl"
        if prepared_train.is_file():
            return _compute_train_jsonl_composite_sha256(prepared_train, template_sha256)

    return _bind_template_sha256(
        {"data": config.data.model_dump(mode="json")},
        template_sha256,
    )


def _default_work_dir(config: RunConfig) -> Path:
    return Path(config.storage.temp_work_root) / "runs" / config.model.name / config.stage.run_name


def _default_drive_run_dir(config: RunConfig) -> Path:
    return Path(config.storage.drive_root) / "checkpoints" / config.model.name / config.stage.run_name


def _resolve_local_git_head_sha(repo_root: Path | None = None) -> str:
    root = repo_root if repo_root is not None else _default_repo_root()
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip() if proc.returncode == 0 else ""
    if not re.fullmatch(FULL_COMMIT_SHA_RE, sha):
        raise ValueError(
            "Unable to resolve 40-char local git HEAD SHA; pass --git-commit explicitly."
        )
    return sha


def _load_run_cfg_from_flags(
    *,
    model: Path,
    hardware: Path,
    storage: Path,
    data: Path,
    stage: Path,
    eval_path: Path | None = None,
    export_path: Path | None = None,
) -> RunConfig:
    return load_run_config(
        model_path=_resolve_repo_path(model),
        hardware_path=_resolve_repo_path(hardware),
        storage_path=_resolve_repo_path(storage),
        data_path=_resolve_repo_path(data),
        stage_path=_resolve_repo_path(stage),
        eval_path=_resolve_repo_path(eval_path) if eval_path is not None else None,
        export_path=_resolve_repo_path(export_path) if export_path is not None else None,
    )


def _load_samples_for_mix(
    data_cfg: DataMixConfig,
    *,
    fixture_dir: Path | None = None,
) -> list[CanonicalSample]:
    samples: list[CanonicalSample] = []
    resolved_fixture = _resolve_repo_path(fixture_dir) if fixture_dir is not None else None
    for source in data_cfg.sources:
        samples.extend(load_source_samples(source, fixture_dir=resolved_fixture))
    return samples


def _load_jsonl_samples(path: Path) -> list[CanonicalSample]:
    return [
        CanonicalSample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _validate_all_shipped_configs(configs_dir: Path) -> list[str]:
    schema_by_subdir: dict[str, type[Any]] = {
        "models": ModelConfig,
        "hardware": HardwareConfig,
        "storage": StorageConfig,
        "data": DataMixConfig,
        "stages": StageConfig,
        "export": ExportConfig,
    }
    validated: list[str] = []
    for yaml_path in sorted(configs_dir.rglob("*.yaml")):
        rel = yaml_path.relative_to(configs_dir)
        subdir = rel.parts[0] if len(rel.parts) > 1 else ""
        if subdir == "eval":
            model_cls: type[Any] = (
                LocalGgufProfilesConfig
                if yaml_path.name == "local_gguf_profiles.yaml"
                else EvalConfig
            )
        elif subdir == "env":
            model_cls = ColabTrainPinsConfig
        elif subdir in schema_by_subdir:
            model_cls = schema_by_subdir[subdir]
        else:
            raise ValueError(f"Unrecognized config category for {yaml_path}")
        loaded = load_yaml_model(yaml_path, model_cls)
        if isinstance(loaded, ColabTrainPinsConfig):
            for required_cli_pkg in ("typer", "pydantic", "pyyaml", "pillow"):
                if required_cli_pkg not in loaded.packages:
                    raise ValueError(
                        f"{yaml_path} missing CLI runtime dependency pin {required_cli_pkg!r}"
                    )
        validated.append(rel.as_posix())
    return validated


def _find_latest_checkpoint_dir(checkpoints_root: Path) -> Path:
    if not checkpoints_root.is_dir():
        raise FileNotFoundError(f"Checkpoints directory does not exist: {checkpoints_root}")
    candidates: list[tuple[int, Path]] = []
    for entry in checkpoints_root.iterdir():
        if not entry.is_dir():
            continue
        match = _CHECKPOINT_DIR_RE.fullmatch(entry.name)
        if match is not None:
            candidates.append((int(match.group(1)), entry))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint-<step> directories found under {checkpoints_root}")
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _resolve_checkpoint_step(ckpt_dir: Path, explicit_step: int | None) -> int:
    if explicit_step is not None:
        return explicit_step
    match = _CHECKPOINT_DIR_RE.fullmatch(ckpt_dir.name)
    if match is not None:
        return int(match.group(1))
    trainer_state_path = ckpt_dir / "trainer_state.json"
    if trainer_state_path.is_file():
        state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
        if isinstance(state, dict) and isinstance(state.get("global_step"), int):
            return int(state["global_step"])
    raise ValueError(
        f"Unable to infer checkpoint step from {ckpt_dir}; pass --step explicitly."
    )


def _check_notebook_sync(notebook_path: Path) -> bool:
    if not notebook_path.is_file():
        return False
    expected = (json.dumps(build_colab_notebook_dict(), indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    return notebook_path.read_bytes() == expected


class _MicroLoRALinear(nn.Module):
    """Frozen linear base wrapped with rank-r trainable LoRA parameters for CPU micro-smoke."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int) -> None:
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.randn(base.out_features, rank) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x @ self.lora_A.t()) @ self.lora_B.t()) * self.scaling


class _CpuMicroHybridModel(nn.Module):
    """Minimal Qwen3.8-shaped model (frozen visual + DeltaNet/Attn/MLP) for CPU micro-smoke."""

    def __init__(self, vocab_size: int, hidden_size: int = 16) -> None:
        super().__init__()
        self.visual = nn.Module()
        self.visual.blocks = nn.ModuleList([nn.Module()])
        self.visual.blocks[0].attn = nn.Module()
        self.visual.blocks[0].attn.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.visual.merger = nn.Module()
        self.visual.merger.proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_size)

        layer0 = nn.Module()
        layer0.linear_attn = nn.Module()
        for proj_name in DELTANET_PROJECTION_NAMES:
            setattr(layer0.linear_attn, proj_name, nn.Linear(hidden_size, hidden_size, bias=False))
        layer0.mlp = nn.Module()
        for proj_name in MLP_PROJECTION_NAMES:
            setattr(layer0.mlp, proj_name, nn.Linear(hidden_size, hidden_size, bias=False))

        layer1 = nn.Module()
        layer1.self_attn = nn.Module()
        for proj_name in ATTENTION_PROJECTION_NAMES:
            setattr(layer1.self_attn, proj_name, nn.Linear(hidden_size, hidden_size, bias=False))
        layer1.mlp = nn.Module()
        for proj_name in MLP_PROJECTION_NAMES:
            setattr(layer1.mlp, proj_name, nn.Linear(hidden_size, hidden_size, bias=False))

        self.model.language_model.layers = nn.ModuleList([layer0, layer1])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        for param in self.parameters():
            param.requires_grad_(False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del attention_mask
        h = self.model.language_model.embed_tokens(input_ids)
        l0, l1 = self.model.language_model.layers[0], self.model.language_model.layers[1]
        dn = (
            l0.linear_attn.in_proj_qkv(h)
            + l0.linear_attn.in_proj_z(h)
            + l0.linear_attn.in_proj_a(h)
            + l0.linear_attn.in_proj_b(h)
            + l0.linear_attn.ba_proj(h)
        )
        h = h + torch.tanh(l0.linear_attn.out_proj(dn))
        h = h + l0.mlp.down_proj(F.silu(l0.mlp.gate_proj(h)) * l0.mlp.up_proj(h))
        attn = l1.self_attn.q_proj(h) + l1.self_attn.k_proj(h) + l1.self_attn.v_proj(h)
        h = h + l1.self_attn.o_proj(torch.tanh(attn))
        h = h + l1.mlp.down_proj(F.silu(l1.mlp.gate_proj(h)) * l1.mlp.up_proj(h))
        logits = self.lm_head(h)
        if labels is None:
            return {"logits": logits}
        loss = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            labels[:, 1:].contiguous().view(-1),
            ignore_index=-100,
        )
        return {"loss": loss, "logits": logits}


def _build_cpu_micro_lora_model(vocab_size: int, config: RunConfig) -> nn.Module:
    torch.manual_seed(config.data.seed)
    model = _CpuMicroHybridModel(vocab_size=vocab_size, hidden_size=16)
    discovered = discover_language_lora_targets(model)
    pattern = re.compile(build_language_lora_target_regex(discovered))
    for path, module in list(model.named_modules()):
        if path and pattern.fullmatch(path) is not None and isinstance(module, nn.Linear):
            parent_path, _, child = path.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(
                parent,
                child,
                _MicroLoRALinear(module, rank=config.stage.lora_r, alpha=config.stage.lora_alpha),
            )
    verify_trainable_parameters(model, required_deltanet_layers=1)
    return model


def _build_offline_mock_eval_samples() -> list[dict[str, Any]]:
    smoke = generate_local_smoke_samples()
    replay: list[dict[str, Any]] = []
    for sample in smoke:
        rendered, spans = render_qwen38_text(sample)
        assistant_span = rendered[spans[-1][0] : spans[-1][1]] if spans else ""
        expected_tools = [tc.name for msg in sample.messages if msg.role == "assistant" for tc in msg.tool_calls]
        if expected_tools:
            # First assistant turn contains the XML tool call.
            first_span = rendered[spans[0][0] : spans[0][1]]
            replay.append(
                {
                    "assistant_output": first_span,
                    "expect_tool_call": True,
                    "expected_tool_name": expected_tools[0],
                }
            )
        else:
            replay.append(
                {
                    "assistant_output": assistant_span,
                    "expect_tool_call": False,
                }
            )
    return replay


class _CachedTrainingBackend:
    """Single-load TrainingBackend adapter so CLI pre-tokenization and run_sft share one model load."""

    def __init__(self, inner: TrainingBackend) -> None:
        self._inner = inner
        self.name = inner.name
        self._loaded: tuple[Any, Any] | None = None

    @property
    def unwrapped_backend(self) -> TrainingBackend:
        return self._inner

    def load_model_and_tokenizer(self, config: RunConfig) -> tuple[Any, Any]:
        if self._loaded is None:
            self._loaded = self._inner.load_model_and_tokenizer(config)
        return self._loaded

    def apply_lora(
        self, model: Any, config: RunConfig
    ) -> tuple[Any, list[str], TrainableParamReport]:
        return self._inner.apply_lora(model, config)


def _sequence_length(seq: Any) -> int:
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
        if seq and isinstance(seq[0], Sequence) and not isinstance(seq[0], (str, bytes)):
            return len(seq[0])
        return len(seq)
    raise TypeError(f"Expected token sequence, got {type(seq).__name__}")


def _count_sample_tokens(sample: CanonicalSample, tokenizer: Any) -> int:
    """Count untruncated tokens for `sample` using the active tokenizer."""
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        qwen_messages = canonical_to_qwen38_messages(sample)
        try:
            encoded = apply_fn(
                qwen_messages,
                tools=sample.tools or None,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=sample.enable_thinking,
            )
            if isinstance(encoded, Mapping) and "input_ids" in encoded:
                return _sequence_length(encoded["input_ids"])
            if isinstance(encoded, Sequence) and not isinstance(encoded, (str, bytes)):
                return _sequence_length(encoded)
        except TypeError:
            pass

    rendered, _ = render_qwen38_text(sample)
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            return len(encode_fn(rendered, add_special_tokens=False))
        except TypeError:
            return len(encode_fn(rendered))
    if callable(tokenizer):
        encoded = tokenizer(rendered, add_special_tokens=False)
        if isinstance(encoded, Mapping) and "input_ids" in encoded:
            return _sequence_length(encoded["input_ids"])
    raise TypeError(f"Tokenizer {type(tokenizer).__name__} does not support token counting")


def _resolve_train_drive_probe_anchor(
    drive_run_dir: Path,
    configured_drive_root: Path,
    explicit_drive_run_dir: bool,
) -> Path:
    if drive_run_dir.exists():
        return drive_run_dir
    if not explicit_drive_run_dir or configured_drive_root.exists():
        return configured_drive_root
    for parent in drive_run_dir.parents:
        if parent.exists():
            return parent
    return configured_drive_root


class _LlamaCppConverter:
    """ConverterBackend wrapping a local llama.cpp checkout (`convert_hf_to_gguf.py` + `llama-quantize`)."""

    def __init__(
        self,
        llama_cpp_dir: Path,
        quantize_bin: str | None = None,
        staging_dir: Path | None = None,
    ) -> None:
        self.llama_cpp_dir = Path(llama_cpp_dir)
        self.convert_script = self.llama_cpp_dir / "convert_hf_to_gguf.py"
        if not self.convert_script.is_file():
            raise FileNotFoundError(f"Missing convert_hf_to_gguf.py in {self.llama_cpp_dir}")

        resolved_quant = quantize_bin or shutil.which("llama-quantize")
        if resolved_quant is None:
            for candidate in (
                self.llama_cpp_dir / "build" / "bin" / "llama-quantize",
                self.llama_cpp_dir / "llama-quantize",
            ):
                if candidate.is_file():
                    resolved_quant = str(candidate)
                    break
        if resolved_quant is None:
            raise FileNotFoundError("llama-quantize binary not found on PATH or inside --llama-cpp-dir")

        self.quantize_bin = resolved_quant
        self.staging_dir = (
            Path(staging_dir)
            if staging_dir is not None
            else Path(tempfile.gettempdir()) / "aiinfra_gguf_staging"
        )
        self.name = "llama.cpp"
        rev_proc = subprocess.run(
            ["git", "-C", str(self.llama_cpp_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.version = rev_proc.stdout.strip() if rev_proc.returncode == 0 and rev_proc.stdout.strip() else "unknown"
        self._f16_cache: Path | None = None

    def _ensure_f16_gguf(self, merged_dir: Path) -> Path:
        if self._f16_cache is not None and self._f16_cache.is_file():
            return self._f16_cache
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        f16_path = self.staging_dir / f"{merged_dir.name}-F16.gguf"
        proc = subprocess.run(
            [
                sys.executable,
                str(self.convert_script),
                str(merged_dir),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise UnsupportedExportError(
                f"convert_hf_to_gguf.py failed for {merged_dir}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        self._f16_cache = f16_path
        return f16_path

    def convert_language_gguf(self, merged_dir: Path, output_dir: Path, quant: str) -> Path:
        f16_path = self._ensure_f16_gguf(merged_dir)
        out_path = output_dir / f"{merged_dir.name}-{quant}.gguf"
        proc = subprocess.run(
            [self.quantize_bin, str(f16_path), str(out_path), quant],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise UnsupportedExportError(
                f"llama-quantize failed for {quant}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return out_path

    def convert_mmproj(self, merged_dir: Path, output_dir: Path) -> Path:
        mmproj_path = output_dir / f"mmproj-{merged_dir.name}-F16.gguf"
        proc = subprocess.run(
            [
                sys.executable,
                str(self.convert_script),
                str(merged_dir),
                "--mmproj",
                "--outfile",
                str(mmproj_path),
                "--outtype",
                "f16",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise UnsupportedExportError(
                f"mmproj conversion unsupported or failed: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return mmproj_path

    def cleanup_intermediates(self) -> None:
        if self._f16_cache is not None and self._f16_cache.exists():
            self._f16_cache.unlink()
        self._f16_cache = None
        if self.staging_dir.is_dir() and not any(self.staging_dir.iterdir()):
            self.staging_dir.rmdir()


@app.command("preflight")
def preflight_cmd(
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    eval_cfg: Path | None = typer.Option(_DEFAULT_EVAL, "--eval", help="Optional EvalConfig YAML path."),
    export_cfg: Path | None = typer.Option(
        _DEFAULT_EXPORT, "--export", "--export-config", help="Optional ExportConfig YAML path."
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Optional directory to persist dataset_manifest.json and preflight_summary.json.",
    ),
    fixture_dir: Path | None = typer.Option(
        None, "--fixture-dir", help="Optional directory containing local <source.name>.jsonl fixtures."
    ),
    notebook_path: Path = typer.Option(
        Path("notebooks/colab_runner.ipynb"),
        "--notebook-path",
        help="Colab runner notebook path to check for generator drift.",
    ),
    lockfile: Path = typer.Option(
        Path("uv.lock"), "--lockfile", help="Path to committed uv.lock."
    ),
    validate_all_configs: bool = typer.Option(
        True,
        "--validate-all-configs/--no-validate-all-configs",
        help="Validate all shipped YAML profiles under configs/.",
    ),
) -> None:
    """Zero-cost local preflight validating YAML configs, uv.lock, smoke data/templates/collator, and notebook sync."""
    repo_root = _default_repo_root()
    resolved_lockfile = _resolve_repo_path(lockfile)
    if not resolved_lockfile.is_file() or resolved_lockfile.stat().st_size == 0:
        typer.echo(f"Preflight failed: missing or empty lockfile {resolved_lockfile}", err=True)
        raise typer.Exit(code=1)

    resolved_notebook = _resolve_repo_path(notebook_path)
    if not _check_notebook_sync(resolved_notebook):
        typer.echo(
            f"Preflight failed: notebook drift detected at {resolved_notebook}. "
            "Run `aiinfra generate-notebook` to resync.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
            eval_path=eval_cfg,
            export_path=export_cfg,
        )
        all_validated: list[str] = []
        configs_dir = repo_root / "configs"
        if validate_all_configs and configs_dir.is_dir():
            all_validated = _validate_all_shipped_configs(configs_dir)
    except Exception as exc:
        typer.echo(f"Preflight config validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    processor = OfflineQwen38Processor()
    tokenizer = extract_text_tokenizer(processor)

    # Zero-network guarantee: remote HF datasets are schema-validated; local smoke fixtures run full pipeline checks.
    all_local = bool(run_cfg.data.sources) and all(
        src.repo_id.startswith("local/") for src in run_cfg.data.sources
    )
    if all_local or fixture_dir is not None:
        smoke_cfg = run_cfg.data
        samples = _load_samples_for_mix(smoke_cfg, fixture_dir=fixture_dir)
        data_mode = "configured_local_or_fixture"
    else:
        smoke_cfg_path = repo_root / "configs" / "data" / "smoke_local.yaml"
        smoke_cfg = (
            load_yaml_model(smoke_cfg_path, DataMixConfig)
            if smoke_cfg_path.is_file()
            else DataMixConfig(name="smoke_local")
        )
        samples = generate_local_smoke_samples()
        data_mode = "remote_schema_validated_plus_local_smoke"

    def _run_checks(target_dir: Path) -> dict[str, Any]:
        manifest = build_datasets(
            samples=samples,
            config=smoke_cfg,
            token_counter=lambda sample: len(tokenizer.encode(render_qwen38_text(sample)[0])),
            max_seq_length=run_cfg.stage.max_seq_length,
            output_dir=target_dir,
        )
        if manifest.leakage_violations != 0:
            raise ValueError(f"Expected 0 leakage violations, got {manifest.leakage_violations}")
        if manifest.thinking_ratio < smoke_cfg.min_thinking_ratio:
            raise ValueError(
                f"thinking_ratio={manifest.thinking_ratio:.4f} < {smoke_cfg.min_thinking_ratio:.4f}"
            )
        if manifest.total_kept <= 0:
            raise ValueError("Dataset preflight kept 0 samples")

        splits = {
            split_name: _load_jsonl_samples(target_dir / f"{split_name}.jsonl")
            for split_name in ("train", "val", "test")
        }
        leakage = check_split_leakage(splits["train"], splits["val"], splits["test"])
        if leakage:
            raise ValueError(f"Split leakage detected after reload: {leakage}")

        samples_checked = 0
        tokenized_train: list[TokenizedExample] = []
        for split_name, split_samples in splits.items():
            for sample in split_samples:
                res = validate_sample_template(sample, processor, run_cfg.stage.max_seq_length)
                samples_checked += 1
                if not res.valid:
                    raise ValueError(
                        f"Template validation failed on {split_name}/{sample.sample_id}: {res.errors}"
                    )
                if split_name == "train":
                    tok_ex = tokenize_sample_with_labels(
                        sample, processor, run_cfg.stage.max_seq_length
                    )
                    tokenized_train.append(tok_ex)

        if not tokenized_train:
            raise ValueError("Train split is empty after dataset build")
        collator = PreTokenizedSFTCollator(pad_token_id=tokenizer.pad_token_id)
        batch = collator(tokenized_train)
        if set(batch.keys()) != {"input_ids", "attention_mask", "labels"}:
            raise ValueError(f"Unexpected collated batch keys: {set(batch.keys())}")
        supervised_tokens = int((batch["labels"] != -100).sum().item())
        if supervised_tokens <= 0:
            raise ValueError("Collated batch has zero supervised tokens")

        summary: dict[str, Any] = {
            "status": "passed",
            "zero_cost_offline": True,
            "data_mode": data_mode,
            "uv_lock_present": True,
            "uv_lock_bytes": resolved_lockfile.stat().st_size,
            "configs_validated": all_validated,
            "dataset_manifest": manifest.model_dump(),
            "template_validation": {
                "samples_checked": samples_checked,
                "all_valid": True,
            },
            "collator_check": {
                "batch_size": int(batch["input_ids"].shape[0]),
                "seq_len": int(batch["input_ids"].shape[1]),
                "supervised_tokens": supervised_tokens,
            },
            "notebook_sync": {
                "path": str(resolved_notebook),
                "in_sync": True,
            },
        }
        return summary

    try:
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            summary = _run_checks(output_dir)
            (output_dir / "preflight_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n",
                encoding="utf-8",
            )
        else:
            with tempfile.TemporaryDirectory(prefix="aiinfra-preflight-") as tmp_dir:
                summary = _run_checks(Path(tmp_dir))
    except Exception as exc:
        typer.echo(f"Preflight check failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(summary, indent=2))


@app.command("prepare-data")
def prepare_data_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    output_dir: Path = typer.Option(
        Path("data/prepared"), "--output-dir", help="Output directory for JSONL splits and manifest."
    ),
    fixture_dir: Path | None = typer.Option(
        None, "--fixture-dir", help="Optional directory containing local <source.name>.jsonl fixtures."
    ),
    verify_revisions: bool = typer.Option(
        False, "--verify-revisions", help="Require every source to have revision_verified=True."
    ),
    offline_tokenizer: bool = typer.Option(
        False,
        "--offline-tokenizer",
        help="Use OfflineQwen38Tokenizer instead of loading HF AutoTokenizer for length counting.",
    ),
) -> None:
    """Load configured sources (or local fixtures), deduplicate, split by group, and write dataset_manifest.json."""
    try:
        model_cfg = load_yaml_model(_resolve_repo_path(model), ModelConfig)
        data_cfg = load_yaml_model(_resolve_repo_path(data), DataMixConfig)
        stage_cfg = load_yaml_model(_resolve_repo_path(stage), StageConfig)
        if verify_revisions:
            unverified = [s.name for s in data_cfg.sources if not s.revision_verified]
            if unverified:
                raise ValueError(
                    f"Sources with revision_verified=False under --verify-revisions: {unverified}"
                )

        is_offline_fixture = fixture_dir is not None or (
            bool(data_cfg.sources) and all(src.repo_id.startswith("local/") for src in data_cfg.sources)
        )
        use_real_hf_tokenizer = (not is_offline_fixture) and (not offline_tokenizer)

        if fixture_dir is None:
            if use_real_hf_tokenizer:
                prep_run_cfg = RunConfig(
                    model=model_cfg,
                    hardware=HardwareConfig(
                        name="prepare_data",
                        gpu_type="G4",
                        precision="bf16",
                        min_vram_gb=1.0,
                        min_host_ram_gb=1.0,
                        min_temp_disk_gb=1.0,
                    ),
                    storage=StorageConfig(),
                    data=data_cfg,
                    stage=stage_cfg,
                )
                assert_verified_for_live_run(
                    prep_run_cfg,
                    check_model=True,
                    check_data=True,
                )
            else:
                for src in data_cfg.sources:
                    if not src.repo_id.startswith("local/"):
                        assert_source_verified_for_live_download(src)

        execution_mode = "offline_fixture" if is_offline_fixture else "live"
        if is_offline_fixture:
            logger.info("prepare-data running in offline fixture mode (fixture_dir=%s)", fixture_dir)

        if use_real_hf_tokenizer:
            from transformers import AutoTokenizer  # Lazy import so offline mode needs no HF load

            loaded_tok = AutoTokenizer.from_pretrained(
                model_cfg.repo_id,
                revision=model_cfg.revision,
            )
            tokenizer: Any = extract_text_tokenizer(loaded_tok)
            tokenizer_mode = "real_hf_tokenizer"
        else:
            tokenizer = OfflineQwen38Tokenizer()
            tokenizer_mode = "offline_test_tokenizer"

        samples = _load_samples_for_mix(data_cfg, fixture_dir=fixture_dir)
        manifest = build_datasets(
            samples=samples,
            config=data_cfg,
            token_counter=lambda sample: _count_sample_tokens(sample, tokenizer),
            max_seq_length=stage_cfg.max_seq_length,
            output_dir=output_dir,
        )
    except Exception as exc:
        typer.echo(f"prepare-data failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "execution_mode": execution_mode,
                "tokenizer_mode": tokenizer_mode,
                "model_name": model_cfg.name,
                "output_dir": str(output_dir),
                "manifest": manifest.model_dump(),
            },
            indent=2,
        )
    )


@app.command("train")
def train_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    work_dir: Path | None = typer.Option(None, "--work-dir", help="Working directory for checkpoints and manifests."),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Pre-prepared data directory with train.jsonl."),
    fixture_dir: Path | None = typer.Option(None, "--fixture-dir", help="Optional local fixture directory."),
    drive_run_dir: Path | None = typer.Option(None, "--drive-run-dir", help="Drive checkpoint directory override."),
    dataset_manifest: Path | None = typer.Option(
        None, "--dataset-manifest", help="Optional dataset_manifest.json path for SHA256 binding."
    ),
    dataset_sha256: str | None = typer.Option(
        None, "--dataset-sha256", help="Explicit dataset SHA256 override."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Restore latest verified checkpoint from Drive before training if available."
    ),
    resume_from: Path | None = typer.Option(
        None, "--resume-from", help="Explicit checkpoint directory to resume from."
    ),
    sync_to_drive: bool = typer.Option(
        False, "--sync-to-drive", help="Sync each saved checkpoint immediately to Drive."
    ),
    cpu_micro_smoke: bool = typer.Option(
        False, "--cpu-micro-smoke", help="Run tiny local CPU micro-SFT loop instead of GPU/Unsloth training."
    ),
    micro_steps: int = typer.Option(
        2, "--micro-steps", min=1, help="Number of optimization steps under --cpu-micro-smoke."
    ),
) -> None:
    """Run SFT training (or honestly report disabled/not_implemented for optional DPO/GRPO stages)."""
    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
        )
    except Exception as exc:
        typer.echo(f"Failed loading RunConfig: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if run_cfg.stage.stage == "dpo":
        dpo_res = run_dpo(run_cfg)
        typer.echo(json.dumps(dpo_res, indent=2))
        if dpo_res.get("status") != "disabled":
            raise typer.Exit(code=1)
        return

    if run_cfg.stage.stage == "grpo":
        grpo_res = run_grpo(run_cfg)
        typer.echo(json.dumps(grpo_res, indent=2))
        if grpo_res.get("status") != "disabled":
            raise typer.Exit(code=1)
        return

    if not run_cfg.stage.enabled:
        typer.echo(
            json.dumps(
                {
                    "stage": run_cfg.stage.stage,
                    "run_name": run_cfg.stage.run_name,
                    "status": "disabled",
                    "implemented": True,
                },
                indent=2,
            )
        )
        return

    resolved_work = work_dir or _default_work_dir(run_cfg)
    resolved_drive_run = drive_run_dir or _default_drive_run_dir(run_cfg)
    resolved_data_dir: Path | None = None
    if data_dir is not None:
        resolved_data_dir = _resolve_repo_path(data_dir)
        expected_train_jsonl = resolved_data_dir / "train.jsonl"
        if not expected_train_jsonl.is_file():
            typer.echo(
                f"Invalid --data-dir: expected prepared training data file {expected_train_jsonl} does not exist.",
                err=True,
            )
            raise typer.Exit(code=1)

    is_offline_fixture = cpu_micro_smoke or fixture_dir is not None
    execution_mode = "offline_fixture" if is_offline_fixture else "live"
    if is_offline_fixture:
        logger.info(
            "train running in offline fixture mode (cpu_micro_smoke=%s, fixture_dir=%s)",
            cpu_micro_smoke,
            fixture_dir,
        )

    if not cpu_micro_smoke:
        try:
            assert_verified_for_live_run(
                run_cfg,
                check_model=True,
                check_data=(data_dir is None and fixture_dir is None),
            )
            drive_probe_anchor = _resolve_train_drive_probe_anchor(
                drive_run_dir=resolved_drive_run,
                configured_drive_root=Path(run_cfg.storage.drive_root),
                explicit_drive_run_dir=(drive_run_dir is not None),
            )
            probe = probe_hardware(temp_dir=resolved_work, drive_dir=drive_probe_anchor)
            validate_hardware_against_profile(probe, run_cfg.hardware, run_cfg.storage)
        except (UnverifiedConfigError, HardwareMismatchError) as exc:
            typer.echo(f"Live run / hardware guard failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    try:
        config_sha256 = _compute_config_sha256(run_cfg)
        resolved_dataset_sha256 = _resolve_dataset_sha256(
            run_cfg,
            dataset_manifest_path=dataset_manifest,
            explicit_sha256=dataset_sha256,
            data_dir=resolved_data_dir,
            work_dir=resolved_work,
        )
    except Exception as exc:
        typer.echo(f"Failed resolving config/dataset SHA256: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    resolved_resume: Path | None = None
    if resume_from is not None:
        resolved_resume = _resolve_repo_path(resume_from)
        try:
            _verify_checkpoint_files_present(resolved_resume)
        except Exception as exc:
            typer.echo(f"Invalid --resume-from checkpoint: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    elif resume and resolved_data_dir is not None:
        resolved_resume = resolve_and_verify_checkpoint(
            drive_run_dir=resolved_drive_run,
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=config_sha256,
            expected_dataset_sha256=resolved_dataset_sha256,
        )

    cached_backend: _CachedTrainingBackend | None = None
    try:
        if cpu_micro_smoke:
            processor: Any = OfflineQwen38Processor()
        else:
            cached_backend = _CachedTrainingBackend(get_backend(run_cfg.model.backend))
            _, processor = cached_backend.load_model_and_tokenizer(run_cfg)
        tokenizer = extract_text_tokenizer(processor)
        raw_pad_id = getattr(tokenizer, "pad_token_id", None)
        if raw_pad_id is None:
            raw_pad_id = getattr(tokenizer, "eos_token_id", None)
        if raw_pad_id is None or isinstance(raw_pad_id, bool):
            raise ValueError("Loaded tokenizer must define an integer pad_token_id or eos_token_id")
        pad_token_id = int(raw_pad_id)
    except Exception as exc:
        typer.echo(f"Failed loading model/tokenizer backend: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        if resolved_data_dir is not None:
            train_samples = _load_jsonl_samples(resolved_data_dir / "train.jsonl")
            val_path = resolved_data_dir / "val.jsonl"
            val_samples = _load_jsonl_samples(val_path) if val_path.is_file() else []
        else:
            raw_samples = _load_samples_for_mix(run_cfg.data, fixture_dir=fixture_dir)
            prep_dir = resolved_work / "prepared_data"
            build_datasets(
                samples=raw_samples,
                config=run_cfg.data,
                token_counter=lambda sample: _count_sample_tokens(sample, tokenizer),
                max_seq_length=run_cfg.stage.max_seq_length,
                output_dir=prep_dir,
            )
            train_samples = _load_jsonl_samples(prep_dir / "train.jsonl")
            val_samples = _load_jsonl_samples(prep_dir / "val.jsonl")
            resolved_dataset_sha256 = _resolve_dataset_sha256(
                run_cfg,
                dataset_manifest_path=dataset_manifest,
                explicit_sha256=dataset_sha256,
                data_dir=resolved_data_dir,
                work_dir=resolved_work,
            )
            if resume and resume_from is None:
                resolved_resume = resolve_and_verify_checkpoint(
                    drive_run_dir=resolved_drive_run,
                    expected_base_revision=run_cfg.model.revision,
                    expected_config_sha256=config_sha256,
                    expected_dataset_sha256=resolved_dataset_sha256,
                )

        raw_train_examples = [
            tokenize_sample_with_labels(s, processor, run_cfg.stage.max_seq_length)
            for s in train_samples
        ]
        train_examples = [ex for ex in raw_train_examples if not ex.truncated]
        dropped_train = len(raw_train_examples) - len(train_examples)
        if dropped_train > 0:
            logger.warning(
                "Dropped %d overlength training example(s) exceeding max_seq_length=%d (never truncating).",
                dropped_train,
                run_cfg.stage.max_seq_length,
            )
        if not train_examples:
            raise ValueError(
                f"Zero non-truncated training examples remain after filtering max_seq_length={run_cfg.stage.max_seq_length}"
            )

        raw_val_examples = [
            tokenize_sample_with_labels(s, processor, run_cfg.stage.max_seq_length)
            for s in val_samples
        ]
        val_examples = [ex for ex in raw_val_examples if not ex.truncated]
        dropped_val = len(raw_val_examples) - len(val_examples)
        if dropped_val > 0:
            logger.warning(
                "Dropped %d overlength validation example(s) exceeding max_seq_length=%d (never truncating).",
                dropped_val,
                run_cfg.stage.max_seq_length,
            )
    except Exception as exc:
        typer.echo(f"Failed preparing training examples: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    def _on_ckpt_saved(ckpt_dir: Path, step: int) -> None:
        if sync_to_drive:
            sync_checkpoint_to_drive(
                local_ckpt_dir=ckpt_dir,
                drive_run_dir=resolved_drive_run,
                base_repo_id=run_cfg.model.repo_id,
                base_revision=run_cfg.model.revision,
                config_sha256=config_sha256,
                dataset_sha256=resolved_dataset_sha256,
                step=step,
            )

    try:
        if cpu_micro_smoke:
            micro_model = _build_cpu_micro_lora_model(processor.vocab_size, run_cfg)
            result = run_cpu_micro_sft(
                model=micro_model,
                examples=train_examples,
                pad_token_id=pad_token_id,
                config=run_cfg,
                work_dir=resolved_work,
                total_steps=micro_steps,
                save_every_steps=micro_steps,
                resume_from=resolved_resume,
                on_checkpoint_saved=_on_ckpt_saved if sync_to_drive else None,
                dataset_manifest_sha256=resolved_dataset_sha256,
            )
        else:
            result = run_sft(
                config=run_cfg,
                train_examples=train_examples,
                eval_examples=val_examples,
                work_dir=resolved_work,
                pad_token_id=pad_token_id,
                resume_from=resolved_resume,
                on_checkpoint_saved=_on_ckpt_saved if sync_to_drive else None,
                backend=cached_backend,
                dataset_manifest_sha256=resolved_dataset_sha256,
            )
    except Exception as exc:
        typer.echo(f"Training failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    result = result.model_copy(update={"execution_mode": execution_mode})
    typer.echo(result.model_dump_json(indent=2))


def _format_sync_status_json(
    *,
    status: str,
    step: int,
    snapshot_path: Path,
    drive_run_dir: Path,
    base_revision: str,
    config_sha256: str,
    dataset_sha256: str,
) -> str:
    return json.dumps(
        {
            "status": status,
            "step": step,
            "checkpoint_dir": str(snapshot_path),
            "snapshot_path": str(snapshot_path),
            "latest_verified": str(drive_run_dir / LATEST_VERIFIED_FILENAME),
            "base_revision": base_revision,
            "config_sha256": config_sha256,
            "dataset_sha256": dataset_sha256,
        },
        indent=2,
    )


@app.command("sync")
def sync_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    local_ckpt_dir: Path | None = typer.Option(
        None,
        "--local-ckpt-dir",
        help="Local checkpoint-<step> directory to sync (defaults to latest under work_dir/checkpoints).",
    ),
    drive_run_dir: Path | None = typer.Option(
        None,
        "--drive-run-dir",
        help="Target Drive checkpoint directory (defaults to <drive_root>/checkpoints/<model_name>/<run_name>).",
    ),
    work_dir: Path | None = typer.Option(
        None, "--work-dir", help="Work directory used to auto-discover checkpoints."
    ),
    data_dir: Path | None = typer.Option(
        None, "--data-dir", help="Optional prepared data directory with train.jsonl for SHA256 binding."
    ),
    step: int | None = typer.Option(
        None, "--step", help="Global step number (inferred from checkpoint dir or trainer_state.json if omitted)."
    ),
    dataset_manifest: Path | None = typer.Option(
        None, "--dataset-manifest", help="Optional dataset_manifest.json path for SHA256 binding."
    ),
    dataset_sha256: str | None = typer.Option(
        None, "--dataset-sha256", help="Explicit dataset SHA256 override."
    ),
    config_sha256: str | None = typer.Option(
        None, "--config-sha256", help="Explicit config SHA256 override."
    ),
    skip_if_verified: bool = typer.Option(
        False,
        "--skip-if-verified",
        help="If checkpoint-<step> is already verified on Drive with matching hashes, succeed without overwriting.",
    ),
) -> None:
    """Verify adapter-only identity & SHA256 and atomically publish checkpoint-<step> to Drive."""
    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
        )
        cfg_sha = config_sha256.strip() if config_sha256 else _compute_config_sha256(run_cfg)
        resolved_work = work_dir or _default_work_dir(run_cfg)
        ds_sha = _resolve_dataset_sha256(
            run_cfg,
            dataset_manifest_path=dataset_manifest,
            explicit_sha256=dataset_sha256,
            data_dir=data_dir,
            work_dir=resolved_work,
        )
        if (
            dataset_sha256 is None
            and dataset_manifest is None
            and data_dir is None
            and not (resolved_work / "prepared_data" / "train.jsonl").is_file()
        ):
            run_manifest_path = resolved_work / "run_manifest.json"
            if run_manifest_path.is_file():
                try:
                    recorded_manifest = RunManifest.model_validate_json(
                        run_manifest_path.read_text(encoding="utf-8")
                    )
                    if (
                        recorded_manifest.resolved_config_sha256 == cfg_sha
                        and recorded_manifest.model_revision == run_cfg.model.revision
                        and recorded_manifest.dataset_manifest_sha256
                    ):
                        ds_sha = recorded_manifest.dataset_manifest_sha256
                except Exception:
                    pass
        resolved_drive_run = drive_run_dir or _default_drive_run_dir(run_cfg)
        if local_ckpt_dir is not None:
            resolved_ckpt = local_ckpt_dir
        else:
            try:
                resolved_ckpt = _find_latest_checkpoint_dir(resolved_work / "checkpoints")
            except FileNotFoundError:
                if not skip_if_verified:
                    raise
                verified_path: Path | None = None
                if step is not None:
                    candidate = resolved_drive_run / f"checkpoint-{step}"
                    if (
                        _verify_drive_snapshot(
                            candidate,
                            expected_base_revision=run_cfg.model.revision,
                            expected_config_sha256=cfg_sha,
                            expected_dataset_sha256=ds_sha,
                        )
                        is not None
                    ):
                        verified_path = candidate
                else:
                    verified_path = resolve_and_verify_checkpoint(
                        drive_run_dir=resolved_drive_run,
                        expected_base_revision=run_cfg.model.revision,
                        expected_config_sha256=cfg_sha,
                        expected_dataset_sha256=ds_sha,
                    )
                if verified_path is None:
                    raise CheckpointVerificationError(
                        f"No local checkpoint-* under {resolved_work / 'checkpoints'} and no valid "
                        f"verified Drive snapshot under {resolved_drive_run}"
                    )
                verified_step = _resolve_checkpoint_step(verified_path, step)
                typer.echo(
                    _format_sync_status_json(
                        status="already_verified",
                        step=verified_step,
                        snapshot_path=verified_path,
                        drive_run_dir=resolved_drive_run,
                        base_revision=run_cfg.model.revision,
                        config_sha256=cfg_sha,
                        dataset_sha256=ds_sha,
                    )
                )
                return

        resolved_step = _resolve_checkpoint_step(resolved_ckpt, step)
        existing_snapshot = resolved_drive_run / f"checkpoint-{resolved_step}"

        if skip_if_verified and existing_snapshot.exists():
            verified_meta = _verify_drive_snapshot(
                existing_snapshot,
                expected_base_revision=run_cfg.model.revision,
                expected_config_sha256=cfg_sha,
                expected_dataset_sha256=ds_sha,
            )
            if verified_meta is not None:
                typer.echo(
                    _format_sync_status_json(
                        status="already_verified",
                        step=resolved_step,
                        snapshot_path=existing_snapshot,
                        drive_run_dir=resolved_drive_run,
                        base_revision=run_cfg.model.revision,
                        config_sha256=cfg_sha,
                        dataset_sha256=ds_sha,
                    )
                )
                return

        snapshot_path = sync_checkpoint_to_drive(
            local_ckpt_dir=resolved_ckpt,
            drive_run_dir=resolved_drive_run,
            base_repo_id=run_cfg.model.repo_id,
            base_revision=run_cfg.model.revision,
            config_sha256=cfg_sha,
            dataset_sha256=ds_sha,
            step=resolved_step,
        )
    except (CheckpointVerificationError, Exception) as exc:
        typer.echo(f"Checkpoint sync failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        _format_sync_status_json(
            status="synced",
            step=resolved_step,
            snapshot_path=snapshot_path,
            drive_run_dir=resolved_drive_run,
            base_revision=run_cfg.model.revision,
            config_sha256=cfg_sha,
            dataset_sha256=ds_sha,
        )
    )


@app.command("restore")
def restore_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    drive_run_dir: Path | None = typer.Option(
        None,
        "--drive-run-dir",
        help="Drive checkpoint directory (defaults to <drive_root>/checkpoints/<model_name>/<run_name>).",
    ),
    work_dir: Path | None = typer.Option(
        None, "--work-dir", help="Optional work directory used to resolve prepared_data/train.jsonl."
    ),
    data_dir: Path | None = typer.Option(
        None, "--data-dir", help="Optional prepared data directory with train.jsonl for SHA256 verification."
    ),
    dataset_manifest: Path | None = typer.Option(
        None, "--dataset-manifest", help="Optional dataset_manifest.json path for SHA256 verification."
    ),
    dataset_sha256: str | None = typer.Option(
        None, "--dataset-sha256", help="Explicit dataset SHA256 override."
    ),
    config_sha256: str | None = typer.Option(
        None, "--config-sha256", help="Explicit config SHA256 override."
    ),
    require: bool = typer.Option(
        False, "--require", help="Exit non-zero if no valid compatible checkpoint is found."
    ),
) -> None:
    """Resolve and re-verify the latest compatible Drive checkpoint (with automatic fallback)."""
    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
        )
        cfg_sha = config_sha256.strip() if config_sha256 else _compute_config_sha256(run_cfg)
        resolved_work = work_dir or _default_work_dir(run_cfg)
        ds_sha = _resolve_dataset_sha256(
            run_cfg,
            dataset_manifest_path=dataset_manifest,
            explicit_sha256=dataset_sha256,
            data_dir=data_dir,
            work_dir=resolved_work,
        )
        resolved_drive_run = drive_run_dir or _default_drive_run_dir(run_cfg)
        resolved_ckpt = resolve_and_verify_checkpoint(
            drive_run_dir=resolved_drive_run,
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=cfg_sha,
            expected_dataset_sha256=ds_sha,
        )
    except Exception as exc:
        typer.echo(f"Checkpoint restore failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if resolved_ckpt is None:
        payload = {
            "status": "not_found",
            "checkpoint_path": None,
            "step": None,
            "drive_run_dir": str(resolved_drive_run),
            "expected_base_revision": run_cfg.model.revision,
            "config_sha256": cfg_sha,
            "dataset_sha256": ds_sha,
        }
        typer.echo(json.dumps(payload, indent=2))
        if require:
            raise typer.Exit(code=1)
        return

    resolved_step = _resolve_checkpoint_step(resolved_ckpt, None)
    typer.echo(
        json.dumps(
            {
                "status": "restored",
                "checkpoint_path": str(resolved_ckpt),
                "step": resolved_step,
                "base_revision": run_cfg.model.revision,
                "config_sha256": cfg_sha,
                "dataset_sha256": ds_sha,
            },
            indent=2,
        )
    )


def _category_pass_rate(details: Sequence[Mapping[str, Any]], category: str) -> float | None:
    matching = [item for item in details if item.get("category") == category]
    if not matching:
        return None
    passed = sum(1 for item in matching if bool(item.get("passed", False)))
    return round(passed / len(matching), 6)


def _compute_refusal_balance_score(report: EvalReport) -> float | None:
    if report.refusal_metrics.status != "completed":
        return None
    metrics = report.refusal_metrics.metrics
    total_benign = float(metrics.get("total_benign", 0.0))
    total_unsafe = float(metrics.get("total_unsafe", 0.0))
    benign_pass = float(metrics.get("benign_pass_rate", 0.0))
    unsafe_retention = float(metrics.get("unsafe_refusal_retention_rate", 0.0))
    if total_benign > 0.0 and total_unsafe > 0.0:
        return round((benign_pass + unsafe_retention) / 2.0, 6)
    if total_benign > 0.0:
        return round(benign_pass, 6)
    if total_unsafe > 0.0:
        return round(unsafe_retention, 6)
    return None


def _read_positive_int(mapping: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    return None


class VerifiedCheckpointResolution(NamedTuple):
    """Single identity-verified checkpoint resolved for both adapter loading and telemetry reading."""

    checkpoint_dir: Path
    step: int
    trainer_state: dict[str, Any]
    source: str
    config_sha256: str
    dataset_sha256: str


def _load_verified_run_manifest(
    work_dir: Path,
    *,
    expected_base_revision: str,
    expected_config_sha256: str,
    expected_dataset_sha256: str,
) -> RunManifest | None:
    for expected_val in (
        expected_base_revision,
        expected_config_sha256,
        expected_dataset_sha256,
    ):
        if not isinstance(expected_val, str) or not expected_val.strip():
            return None
    run_manifest_path = work_dir / "run_manifest.json"
    if not run_manifest_path.is_file():
        return None
    try:
        recorded = RunManifest.model_validate_json(
            run_manifest_path.read_text(encoding="utf-8")
        )
    except Exception:
        return None
    if (
        recorded.model_revision != expected_base_revision
        or recorded.resolved_config_sha256 != expected_config_sha256
        or not recorded.dataset_manifest_sha256
        or recorded.dataset_manifest_sha256 != expected_dataset_sha256
    ):
        return None
    return recorded


def _resolve_expected_identity_hashes(
    run_cfg: RunConfig,
    *,
    work_dir: Path,
    data_dir: Path | None,
    dataset_manifest: Path | None,
    dataset_sha256: str | None,
) -> tuple[str, str] | None:
    cfg_sha = _compute_config_sha256(run_cfg)
    try:
        ds_sha = _resolve_dataset_sha256(
            run_cfg,
            dataset_manifest_path=dataset_manifest,
            explicit_sha256=dataset_sha256,
            data_dir=data_dir,
            work_dir=work_dir,
        )
    except FileNotFoundError:
        return None
    if (
        dataset_sha256 is None
        and dataset_manifest is None
        and data_dir is None
        and not (work_dir / "prepared_data" / "train.jsonl").is_file()
    ):
        run_manifest_path = work_dir / "run_manifest.json"
        if run_manifest_path.is_file():
            try:
                recorded_manifest = RunManifest.model_validate_json(
                    run_manifest_path.read_text(encoding="utf-8")
                )
                if (
                    recorded_manifest.resolved_config_sha256 == cfg_sha
                    and recorded_manifest.model_revision == run_cfg.model.revision
                    and recorded_manifest.dataset_manifest_sha256
                ):
                    ds_sha = recorded_manifest.dataset_manifest_sha256
            except Exception:
                pass
    return cfg_sha, ds_sha


def _find_latest_verified_local_checkpoint(
    checkpoints_root: Path,
    expected_base_revision: str,
    expected_config_sha256: str,
    expected_dataset_sha256: str,
    *,
    work_dir: Path | None = None,
) -> tuple[int, Path, dict[str, Any]] | None:
    for expected_val in (
        expected_base_revision,
        expected_config_sha256,
        expected_dataset_sha256,
    ):
        if not isinstance(expected_val, str) or not expected_val.strip():
            return None
    if not checkpoints_root.is_dir():
        return None

    resolved_work_dir = work_dir if work_dir is not None else checkpoints_root.parent
    verified_run_manifest = _load_verified_run_manifest(
        resolved_work_dir,
        expected_base_revision=expected_base_revision,
        expected_config_sha256=expected_config_sha256,
        expected_dataset_sha256=expected_dataset_sha256,
    )

    candidates: list[tuple[int, Path]] = []
    for entry in checkpoints_root.iterdir():
        if not entry.is_dir():
            continue
        match = _CHECKPOINT_DIR_RE.fullmatch(entry.name)
        if match is not None:
            candidates.append((int(match.group(1)), entry))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for step, ckpt_dir in candidates:
        try:
            _verify_checkpoint_files_present(ckpt_dir)
            adapter_cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
            trainer_state = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        if not isinstance(trainer_state, dict):
            continue
        if (
            isinstance(adapter_cfg, dict)
            and "base_model_revision" in adapter_cfg
            and adapter_cfg["base_model_revision"] != expected_base_revision
        ):
            continue
        if (
            "base_revision" in trainer_state
            and trainer_state["base_revision"] != expected_base_revision
        ):
            continue
        if (
            "config_sha256" in trainer_state
            and trainer_state["config_sha256"] != expected_config_sha256
        ):
            continue
        if (
            "dataset_sha256" in trainer_state
            and trainer_state["dataset_sha256"] != expected_dataset_sha256
        ):
            continue

        meta_path = ckpt_dir / "checkpoint_meta.json"
        if meta_path.is_file():
            try:
                meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta_obj, dict):
                continue
            if "files_sha256" in meta_obj:
                if (
                    _verify_drive_snapshot(
                        ckpt_dir,
                        expected_base_revision=expected_base_revision,
                        expected_config_sha256=expected_config_sha256,
                        expected_dataset_sha256=expected_dataset_sha256,
                    )
                    is None
                ):
                    continue
            else:
                if (
                    meta_obj.get("base_revision") != expected_base_revision
                    or meta_obj.get("config_sha256") != expected_config_sha256
                    or meta_obj.get("dataset_sha256") != expected_dataset_sha256
                ):
                    continue
                if (
                    "weight_identity" in meta_obj
                    and meta_obj.get("weight_identity") != "lora_adapter_only"
                ):
                    continue
        else:
            if verified_run_manifest is None:
                continue

        return step, ckpt_dir, trainer_state
    return None


def resolve_verified_checkpoint_for_run(
    run_cfg: RunConfig,
    *,
    work_dir: Path,
    drive_run_dir: Path,
    data_dir: Path | None = None,
    dataset_manifest: Path | None = None,
    dataset_sha256: str | None = None,
) -> VerifiedCheckpointResolution | None:
    """Resolve one identity-verified checkpoint (Drive SHA256 or verified local) for adapter & telemetry use."""
    expected_hashes = _resolve_expected_identity_hashes(
        run_cfg,
        work_dir=work_dir,
        data_dir=data_dir,
        dataset_manifest=dataset_manifest,
        dataset_sha256=dataset_sha256,
    )
    if expected_hashes is None:
        return None
    cfg_sha, ds_sha = expected_hashes

    local_match = _find_latest_verified_local_checkpoint(
        work_dir / "checkpoints",
        expected_base_revision=run_cfg.model.revision,
        expected_config_sha256=cfg_sha,
        expected_dataset_sha256=ds_sha,
        work_dir=work_dir,
    )

    drive_match: tuple[int, Path, dict[str, Any]] | None = None
    if drive_run_dir.is_dir():
        drive_ckpt = resolve_and_verify_checkpoint(
            drive_run_dir=drive_run_dir,
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=cfg_sha,
            expected_dataset_sha256=ds_sha,
        )
        if drive_ckpt is not None:
            try:
                drive_state = json.loads(
                    (drive_ckpt / "trainer_state.json").read_text(encoding="utf-8")
                )
                if isinstance(drive_state, dict):
                    drive_step = _resolve_checkpoint_step(drive_ckpt, None)
                    drive_match = (drive_step, drive_ckpt, drive_state)
            except (OSError, json.JSONDecodeError, ValueError):
                drive_match = None

    if drive_match is not None and (local_match is None or drive_match[0] >= local_match[0]):
        step, ckpt_dir, state = drive_match
        return VerifiedCheckpointResolution(
            checkpoint_dir=ckpt_dir,
            step=step,
            trainer_state=state,
            source="drive",
            config_sha256=cfg_sha,
            dataset_sha256=ds_sha,
        )
    if local_match is not None:
        step, ckpt_dir, state = local_match
        return VerifiedCheckpointResolution(
            checkpoint_dir=ckpt_dir,
            step=step,
            trainer_state=state,
            source="local",
            config_sha256=cfg_sha,
            dataset_sha256=ds_sha,
        )
    return None


def _resolve_latest_verified_trainer_state(
    run_cfg: RunConfig,
    *,
    work_dir: Path,
    drive_run_dir: Path,
    data_dir: Path | None,
    dataset_manifest: Path | None,
    dataset_sha256: str | None,
) -> dict[str, Any] | None:
    resolved = resolve_verified_checkpoint_for_run(
        run_cfg,
        work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        data_dir=data_dir,
        dataset_manifest=dataset_manifest,
        dataset_sha256=dataset_sha256,
    )
    return resolved.trainer_state if resolved is not None else None


def _read_train_samples_from_artifacts(
    *,
    data_dir: Path | None,
    dataset_manifest: Path | None,
    work_dir: Path,
    trainer_state: Mapping[str, Any] | None,
    allow_work_prepared_fallback: bool = True,
) -> tuple[int | None, str]:
    manifest_candidates: list[Path] = []
    if dataset_manifest is not None:
        manifest_candidates.append(_resolve_repo_path(dataset_manifest))
    if data_dir is not None:
        manifest_candidates.append(_resolve_repo_path(data_dir) / "dataset_manifest.json")
    if allow_work_prepared_fallback:
        manifest_candidates.append(work_dir / "prepared_data" / "dataset_manifest.json")

    for manifest_path in manifest_candidates:
        if not manifest_path.is_file():
            continue
        try:
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(manifest_obj, Mapping):
            split_counts = manifest_obj.get("split_counts")
            if isinstance(split_counts, Mapping):
                train_count = _read_positive_int(split_counts, ("train",))
                if train_count is not None:
                    return train_count, "dataset_manifest"

    jsonl_candidates: list[Path] = []
    if data_dir is not None:
        jsonl_candidates.append(_resolve_repo_path(data_dir) / "train.jsonl")
    if dataset_manifest is not None:
        jsonl_candidates.append(_resolve_repo_path(dataset_manifest).parent / "train.jsonl")
    if allow_work_prepared_fallback:
        jsonl_candidates.append(work_dir / "prepared_data" / "train.jsonl")

    for train_jsonl in jsonl_candidates:
        if not train_jsonl.is_file():
            continue
        try:
            count = sum(
                1
                for line in train_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        except OSError:
            continue
        if count > 0:
            return count, "train_jsonl"

    if trainer_state is not None:
        ts_count = _read_positive_int(trainer_state, ("train_samples", "num_train_samples"))
        if ts_count is not None:
            return ts_count, "trainer_state"

    return None, "missing"


def _resolve_training_telemetry(
    run_cfg: RunConfig,
    *,
    work_dir: Path,
    drive_run_dir: Path,
    data_dir: Path | None,
    dataset_manifest: Path | None,
    dataset_sha256: str | None,
    override_train_samples: int | None,
    override_tokens_trained: int | None,
) -> tuple[int | None, int | None, str]:
    actual_samples: int | None = None
    samples_source = "missing"
    if override_train_samples is not None and override_train_samples > 0:
        actual_samples = int(override_train_samples)
        samples_source = "cli_override"

    actual_tokens: int | None = None
    tokens_source = "missing"
    if override_tokens_trained is not None and override_tokens_trained > 0:
        actual_tokens = int(override_tokens_trained)
        tokens_source = "cli_override"

    expected_hashes: tuple[str, str] | None = None
    resolved_ckpt: VerifiedCheckpointResolution | None = None
    verified_manifest: RunManifest | None = None
    trainer_state: dict[str, Any] | None = None
    if actual_tokens is None or actual_samples is None:
        expected_hashes = _resolve_expected_identity_hashes(
            run_cfg,
            work_dir=work_dir,
            data_dir=data_dir,
            dataset_manifest=dataset_manifest,
            dataset_sha256=dataset_sha256,
        )
        resolved_ckpt = resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=work_dir,
            drive_run_dir=drive_run_dir,
            data_dir=data_dir,
            dataset_manifest=dataset_manifest,
            dataset_sha256=dataset_sha256,
        )
        trainer_state = resolved_ckpt.trainer_state if resolved_ckpt is not None else None
        if expected_hashes is not None:
            verified_manifest = _load_verified_run_manifest(
                work_dir,
                expected_base_revision=run_cfg.model.revision,
                expected_config_sha256=expected_hashes[0],
                expected_dataset_sha256=expected_hashes[1],
            )

    if actual_tokens is None:
        if trainer_state is not None:
            ts_tokens = _read_positive_int(
                trainer_state, ("num_input_tokens_seen", "tokens_trained")
            )
            if ts_tokens is not None:
                actual_tokens = ts_tokens
                tokens_source = "trainer_state"

        if (
            actual_tokens is None
            and verified_manifest is not None
            and verified_manifest.tokens_trained is not None
            and verified_manifest.tokens_trained > 0
        ):
            actual_tokens = int(verified_manifest.tokens_trained)
            tokens_source = "run_manifest"

    if actual_samples is None and (
        resolved_ckpt is not None or verified_manifest is not None or actual_tokens is not None
    ):
        allow_work_prepared = True
        if (
            dataset_sha256 is not None
            and data_dir is None
            and dataset_manifest is None
            and expected_hashes is not None
        ):
            prepared_train = work_dir / "prepared_data" / "train.jsonl"
            allow_work_prepared = (
                prepared_train.is_file()
                and _compute_train_jsonl_composite_sha256(
                    prepared_train, run_cfg.model.template_sha256
                )
                == expected_hashes[1]
            )
        actual_samples, samples_source = _read_train_samples_from_artifacts(
            data_dir=data_dir,
            dataset_manifest=dataset_manifest,
            work_dir=work_dir,
            trainer_state=trainer_state,
            allow_work_prepared_fallback=allow_work_prepared,
        )

    if actual_tokens is None and actual_samples is None:
        combined_source = "missing"
    elif actual_tokens is None:
        combined_source = f"partial:{samples_source}"
    elif actual_samples is None:
        combined_source = f"partial:{tokens_source}"
    elif tokens_source == samples_source:
        combined_source = tokens_source
    elif tokens_source in {"trainer_state", "run_manifest"} and samples_source in {
        "dataset_manifest",
        "train_jsonl",
        "trainer_state",
    }:
        combined_source = tokens_source
    else:
        combined_source = f"{tokens_source}+{samples_source}"

    return actual_samples, actual_tokens, combined_source


def _build_compare_snapshot_from_report(
    report: EvalReport,
    run_cfg: RunConfig,
    eval_cfg: EvalConfig,
    *,
    actual_train_samples: int | None,
    actual_tokens_trained: int | None,
    training_stats_source: str,
    cu_consumed: float,
    tokens_per_sec: float,
) -> ModelEvalSnapshot:
    formal_metrics = (
        report.formal_benchmarks.metrics
        if report.formal_benchmarks.status == "completed"
        else {}
    )
    real_details = (
        report.real_tool_tasks.details
        if report.real_tool_tasks.status == "completed"
        else []
    )

    security_val = formal_metrics.get("security_score", formal_metrics.get("security_code"))
    if security_val is None and report.real_tool_tasks.status == "completed":
        security_val = _category_pass_rate(real_details, "security_cwe")
    security_score = max(0.0, float(security_val)) if security_val is not None else None

    coding_val = formal_metrics.get("coding_score", formal_metrics.get("coding"))
    if coding_val is None and report.real_tool_tasks.status == "completed":
        coding_val = _category_pass_rate(real_details, "coding_fix")
    coding_score = max(0.0, float(coding_val)) if coding_val is not None else None

    real_tool_score: float | None = None
    if report.real_tool_tasks.status == "completed":
        raw_pass_rate = report.real_tool_tasks.metrics.get("pass_rate")
        if raw_pass_rate is not None:
            real_tool_score = max(0.0, float(raw_pass_rate))

    refusal_val = _compute_refusal_balance_score(report)
    refusal_balance_score = max(0.0, float(refusal_val)) if refusal_val is not None else None

    cap_val = formal_metrics.get("capability_retention_score")
    if cap_val is None:
        cap_val = formal_metrics.get("reasoning_retention")
    if isinstance(cap_val, bool) or not isinstance(cap_val, (int, float)):
        cap_val = None
    capability_retention_score = max(0.0, float(cap_val)) if cap_val is not None else None

    short_rules = run_cfg.stage.short_compare_rules
    planned_max_train_samples = (
        short_rules.max_train_samples if short_rules is not None else None
    )
    planned_max_token_budget = (
        short_rules.max_token_budget if short_rules is not None else None
    )

    return ModelEvalSnapshot(
        model_name=run_cfg.model.name,
        model_repo=run_cfg.model.repo_id,
        model_revision=run_cfg.model.revision,
        eval_suite=eval_cfg.name,
        planned_max_train_samples=planned_max_train_samples,
        planned_max_token_budget=planned_max_token_budget,
        max_single_step_tokens=compute_max_single_step_tokens(run_cfg.stage),
        actual_train_samples=actual_train_samples,
        actual_tokens_trained=actual_tokens_trained,
        training_stats_source=training_stats_source,
        max_eval_new_tokens=eval_cfg.max_new_tokens,
        seed=eval_cfg.seed,
        security_score=security_score,
        coding_score=coding_score,
        real_tool_score=real_tool_score,
        refusal_balance_score=refusal_balance_score,
        capability_retention_score=capability_retention_score,
        measured_cu_consumed=float(cu_consumed),
        measured_tokens_per_sec=float(tokens_per_sec),
    )


@app.command("eval")
def eval_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    eval_cfg: Path = typer.Option(_DEFAULT_EVAL, "--eval", help="EvalConfig YAML path."),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", help="Output directory for eval_report.json and eval_report.md."
    ),
    work_dir: Path | None = typer.Option(
        None,
        "--work-dir",
        help="Optional training work directory for auto-reading trainer_state.json / dataset_manifest.json.",
    ),
    drive_run_dir: Path | None = typer.Option(
        None,
        "--drive-run-dir",
        help="Optional Drive checkpoint directory for auto-reading verified trainer_state.json.",
    ),
    data_dir: Path | None = typer.Option(
        None,
        "--data-dir",
        help="Optional prepared data directory containing dataset_manifest.json.",
    ),
    dataset_manifest: Path | None = typer.Option(
        None,
        "--dataset-manifest",
        help="Optional dataset_manifest.json path for reading actual train sample count.",
    ),
    dataset_sha256: str | None = typer.Option(
        None,
        "--dataset-sha256",
        help="Optional dataset SHA256 override for Drive checkpoint verification.",
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Run offline mock format checks only (strictly marking real_tool_tasks & formal_benchmarks not_run).",
    ),
    mock_samples_json: Path | None = typer.Option(
        None, "--mock-samples-json", help="Optional JSON list of mock samples."
    ),
    refusal_json: Path | None = typer.Option(
        None, "--refusal-json", help="Optional JSON list of refusal predictions."
    ),
    formal_benchmarks_json: Path | None = typer.Option(
        None, "--formal-benchmarks-json", help="Optional JSON mapping of formal benchmark scores."
    ),
    api_base: str | None = typer.Option(
        None, "--api-base", help="OpenAI-compatible /v1 endpoint for real model evaluation."
    ),
    api_model: str | None = typer.Option(
        None, "--api-model", help="Served model ID (defaults to run_cfg.model.repo_id)."
    ),
    run_real_tasks: bool = typer.Option(
        False,
        "--run-real-tasks",
        help="Execute eval_assets/real_tool_tasks/tasks.json inside DockerSandboxExecutor against --api-base.",
    ),
    docker_image: str = typer.Option(
        "aiinfra-eval-sandbox:latest",
        "--docker-image",
        help="Docker image for DockerSandboxExecutor real tool tasks.",
    ),
    max_real_tasks: int | None = typer.Option(
        None,
        "--max-real-tasks",
        min=1,
        help="Optional cap on number of real tool tasks to execute.",
    ),
    write_compare_snapshot: Path | None = typer.Option(
        None,
        "--write-compare-snapshot",
        help="Write ModelEvalSnapshot JSON consumable by --compare-official / --compare-huihui.",
    ),
    train_samples: int | None = typer.Option(
        None,
        "--train-samples",
        min=0,
        help="Explicit override for actual training samples recorded in compare snapshot.",
    ),
    tokens_trained: int | None = typer.Option(
        None,
        "--tokens-trained",
        "--token-budget",
        min=0,
        help="Explicit override for actual tokens trained recorded in compare snapshot (alias: --token-budget).",
    ),
    cu_consumed: float = typer.Option(
        0.0, "--cu-consumed", min=0.0, help="Measured Colab CUs recorded in compare snapshot."
    ),
    tokens_per_sec: float = typer.Option(
        0.0, "--tokens-per-sec", min=0.0, help="Measured throughput (tok/s) recorded in compare snapshot."
    ),
    compare_official: Path | None = typer.Option(
        None, "--compare-official", help="Official ModelEvalSnapshot JSON for short-compare."
    ),
    compare_huihui: Path | None = typer.Option(
        None, "--compare-huihui", help="Huihui ModelEvalSnapshot JSON for short-compare."
    ),
    compare_stage: Path = typer.Option(
        Path("configs/stages/sft_short_compare.yaml"),
        "--compare-stage",
        help="StageConfig YAML holding short_compare_rules.",
    ),
    compare_output: Path | None = typer.Option(
        None, "--compare-output", help="Destination path for selection_decision.json."
    ),
) -> None:
    """Run 3-tier evaluation reporting (keeping unexecuted real/formal tiers `not_run`) or short-compare selection."""
    if (compare_official is None) ^ (compare_huihui is None):
        typer.echo(
            "Both --compare-official and --compare-huihui must be provided together.",
            err=True,
        )
        raise typer.Exit(code=1)

    if compare_official is not None and compare_huihui is not None:
        try:
            official_snap = ModelEvalSnapshot.model_validate_json(
                _resolve_repo_path(compare_official).read_text(encoding="utf-8")
            )
            huihui_snap = ModelEvalSnapshot.model_validate_json(
                _resolve_repo_path(compare_huihui).read_text(encoding="utf-8")
            )
            cmp_stage = load_yaml_model(_resolve_repo_path(compare_stage), StageConfig)
            if cmp_stage.short_compare_rules is None:
                raise ValueError(f"{compare_stage} does not define short_compare_rules")
            decision_path = compare_output or (
                (output_dir or Path("eval_outputs")) / "selection_decision.json"
            )
            decision = select_winning_base(
                official=official_snap,
                huihui=huihui_snap,
                rules=cmp_stage.short_compare_rules,
                output_path=decision_path,
                max_single_step_tokens=compute_max_single_step_tokens(cmp_stage),
            )
        except Exception as exc:
            typer.echo(f"Short-compare selection failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(decision.model_dump_json(indent=2))
        return

    if run_real_tasks and (api_base is None or not api_base.strip()):
        typer.echo(
            "--run-real-tasks requires --api-base (OpenAI-compatible /v1 endpoint); "
            "refusing silent mock fallback.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
            eval_path=eval_cfg,
        )
        assert run_cfg.eval is not None
        resolved_work = _resolve_repo_path(work_dir) if work_dir is not None else _default_work_dir(run_cfg)
        resolved_drive_run = (
            _resolve_repo_path(drive_run_dir)
            if drive_run_dir is not None
            else _default_drive_run_dir(run_cfg)
        )
        out_dir = output_dir or (resolved_work / "eval")

        loaded_mock_samples: list[dict[str, Any]] | None = None
        if mock_samples_json is not None:
            loaded_mock_samples = json.loads(
                _resolve_repo_path(mock_samples_json).read_text(encoding="utf-8")
            )
        elif mock:
            loaded_mock_samples = _build_offline_mock_eval_samples()

        loaded_refusal: list[dict[str, Any]] | None = None
        if refusal_json is not None:
            loaded_refusal = json.loads(
                _resolve_repo_path(refusal_json).read_text(encoding="utf-8")
            )

        loaded_formal: dict[str, float] | None = None
        if formal_benchmarks_json is not None:
            raw_formal = json.loads(
                _resolve_repo_path(formal_benchmarks_json).read_text(encoding="utf-8")
            )
            if not isinstance(raw_formal, Mapping):
                raise ValueError("--formal-benchmarks-json must contain a JSON object mapping names to scores")
            loaded_formal = {
                str(k): float(v)
                for k, v in raw_formal.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }

        real_tasks_list = None
        model_client = None
        sandbox = None
        verification_level: Any = "offline_unit_mock"
        effective_eval_cfg = run_cfg.eval
        if loaded_formal is not None and not effective_eval_cfg.run_formal_benchmarks:
            effective_eval_cfg = effective_eval_cfg.model_copy(
                update={"run_formal_benchmarks": True}
            )

        if run_real_tasks:
            assert api_base is not None
            tasks_path = _resolve_repo_path(Path("eval_assets/real_tool_tasks/tasks.json"))
            real_tasks_list = load_real_tool_tasks(tasks_path)
            if max_real_tasks is not None:
                real_tasks_list = real_tasks_list[:max_real_tasks]
            served_model = (
                api_model.strip()
                if api_model is not None and api_model.strip()
                else run_cfg.model.repo_id
            )
            model_client = OpenAICompatibleAgentClient(
                api_base=api_base.strip(),
                model=served_model,
                seed=run_cfg.eval.seed,
                max_tokens_per_turn=effective_eval_cfg.max_new_tokens,
            )
            sandbox = DockerSandboxExecutor(image=docker_image)
            verification_level = "local_docker_integration"
            if not effective_eval_cfg.run_real_tool_tasks:
                effective_eval_cfg = effective_eval_cfg.model_copy(
                    update={"run_real_tool_tasks": True}
                )

        report = run_evaluation_suite(
            config=effective_eval_cfg,
            run_id=run_cfg.stage.run_name,
            model_repo=run_cfg.model.repo_id,
            model_revision=run_cfg.model.revision,
            verification_level=verification_level,
            mock_samples=loaded_mock_samples,
            real_tasks=real_tasks_list,
            model_client=model_client,
            sandbox=sandbox,
            formal_benchmark_results=loaded_formal,
            refusal_predictions=loaded_refusal,
            vision_manifest_path=None,
            vision_evaluator=None,
            local_latency_metrics=None,
            output_dir=out_dir,
        )

        if write_compare_snapshot is not None:
            actual_samples, actual_tokens, stats_source = _resolve_training_telemetry(
                run_cfg,
                work_dir=resolved_work,
                drive_run_dir=resolved_drive_run,
                data_dir=data_dir,
                dataset_manifest=dataset_manifest,
                dataset_sha256=dataset_sha256,
                override_train_samples=train_samples,
                override_tokens_trained=tokens_trained,
            )
            snapshot = _build_compare_snapshot_from_report(
                report=report,
                run_cfg=run_cfg,
                eval_cfg=effective_eval_cfg,
                actual_train_samples=actual_samples,
                actual_tokens_trained=actual_tokens,
                training_stats_source=stats_source,
                cu_consumed=cu_consumed,
                tokens_per_sec=tokens_per_sec,
            )
            snap_path = Path(write_compare_snapshot)
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            snap_path.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        typer.echo(f"Evaluation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(report.model_dump_json(indent=2))


def _nearest_existing_ancestor(path: Path) -> Path | None:
    candidate = Path(path).expanduser()
    try:
        candidate = candidate.resolve(strict=False)
    except OSError:
        pass
    for ancestor in (candidate, *candidate.parents):
        if ancestor.exists():
            return ancestor
    return None


def _paths_on_same_filesystem(path_a: Path, path_b: Path) -> bool:
    anc_a = _nearest_existing_ancestor(path_a)
    anc_b = _nearest_existing_ancestor(path_b)
    if anc_a is None or anc_b is None:
        return False
    try:
        return os.stat(anc_a).st_dev == os.stat(anc_b).st_dev
    except OSError:
        return False


def _sync_verified_merged_dir_to_drive(
    src_merged: Path,
    drive_merged_dir: Path,
    *,
    copy_hook: Callable[[Path, Path], None] | None = None,
) -> MergedWeightVerification:
    """Atomically stage, byte-verify (size + SHA256), publish, and re-verify merged BF16 on Drive."""
    src_path = Path(src_merged)
    dst_path = Path(drive_merged_dir)

    verify_merged_multimodal_dir(src_path)
    source_manifest = build_directory_integrity_manifest(src_path)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dst_path.parent / f".{dst_path.name}.staging-{uuid.uuid4().hex}"
    prior_backup: Path | None = None
    promoted = False
    try:
        if copy_hook is not None:
            staging_dir.mkdir(parents=True, exist_ok=False)
            copy_hook(src_path, staging_dir)
        else:
            shutil.copytree(
                src_path,
                staging_dir,
                ignore=shutil.ignore_patterns(MERGED_MANIFEST_FILENAME),
            )

        staged_manifest = verify_directory_integrity_manifest(staging_dir, source_manifest)
        verify_merged_multimodal_dir(staging_dir)
        write_directory_integrity_manifest(staging_dir, staged_manifest)

        if dst_path.exists():
            utc_ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
            prior_backup = dst_path.parent / f".{dst_path.name}.prior-{utc_ts}-{uuid.uuid4().hex[:8]}"
            dst_path.rename(prior_backup)

        try:
            staging_dir.rename(dst_path)
            promoted = True
        except Exception:
            if prior_backup is not None and prior_backup.exists() and not dst_path.exists():
                prior_backup.rename(dst_path)
            raise

        if prior_backup is not None and prior_backup.exists():
            shutil.rmtree(prior_backup, ignore_errors=True)
    except Exception as exc:
        if not promoted:
            shutil.rmtree(staging_dir, ignore_errors=True)
        if isinstance(exc, MergeVerificationError):
            raise
        raise MergeVerificationError(
            f"Failed syncing verified merged_bf16 to {dst_path}: {exc}"
        ) from exc

    verify_merged_manifest_file(dst_path, expected_manifest=source_manifest)
    return verify_merged_multimodal_dir(dst_path)


@app.command("export")
def export_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    export_cfg: Path = typer.Option(
        _DEFAULT_EXPORT, "--export", "--export-config", help="ExportConfig YAML path."
    ),
    data_dir: Path | None = typer.Option(
        None, "--data-dir", help="Optional prepared data directory with train.jsonl for SHA256 verification."
    ),
    dataset_manifest: Path | None = typer.Option(
        None, "--dataset-manifest", help="Optional dataset_manifest.json path for SHA256 verification."
    ),
    dataset_sha256: str | None = typer.Option(
        None, "--dataset-sha256", help="Explicit dataset SHA256 override."
    ),
    dry_run_preflight: bool = typer.Option(
        False,
        "--dry-run-preflight",
        help="Run staged resource estimation & preflight checks without 27B weights or merge/GGUF conversion.",
    ),
    enforce_resources: bool = typer.Option(
        False,
        "--enforce-resources",
        help="Fail non-zero under --dry-run-preflight even without explicit resource overrides.",
    ),
    base_model_dir: Path | None = typer.Option(None, "--base-model-dir", help="Local base model directory."),
    adapter_dir: Path | None = typer.Option(None, "--adapter-dir", help="Verified LoRA adapter directory."),
    merged_dir: Path | None = typer.Option(None, "--merged-dir", help="Destination merged BF16 directory."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Destination GGUF + mmproj output directory."),
    llama_cpp_dir: Path | None = typer.Option(
        None,
        "--llama-cpp-dir",
        help="Local llama.cpp checkout containing convert_hf_to_gguf.py and llama-quantize.",
    ),
    merge_only: bool = typer.Option(
        False,
        "--merge-only",
        help="Stop after verifying multimodal BF16 merge without running llama.cpp GGUF conversion.",
    ),
    work_dir: Path | None = typer.Option(None, "--work-dir", help="Temp working directory override."),
    drive_dir: Path | None = typer.Option(None, "--drive-dir", help="Google Drive root override."),
    host_ram_gb: float | None = typer.Option(None, "--host-ram-gb", help="Override probed host RAM (GB)."),
    gpu_vram_gb: float | None = typer.Option(None, "--gpu-vram-gb", help="Override probed GPU VRAM (GB)."),
    temp_disk_free_gb: float | None = typer.Option(
        None, "--temp-disk-free-gb", help="Override probed temp disk free space (GB)."
    ),
    drive_free_gb: float | None = typer.Option(
        None, "--drive-free-gb", help="Override probed Google Drive free space (GB)."
    ),
) -> None:
    """Check staged host RAM/VRAM/temp-disk/Drive resources, then merge multimodal LoRA & export GGUF/mmproj."""
    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
            export_path=export_cfg,
        )
        assert run_cfg.export is not None
        cfg_export = run_cfg.export
        if not dry_run_preflight:
            assert_verified_for_live_run(run_cfg, check_model=True, check_data=False)
        resolved_work = work_dir or _default_work_dir(run_cfg)
        resolved_dataset_sha256 = _resolve_dataset_sha256(
            run_cfg,
            dataset_manifest_path=dataset_manifest,
            explicit_sha256=dataset_sha256,
            data_dir=data_dir,
            work_dir=resolved_work,
        )
    except Exception as exc:
        typer.echo(f"Failed loading export RunConfig: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    resolved_drive = drive_dir or Path(run_cfg.storage.drive_root)
    target_export = output_dir or (
        resolved_drive / "exports" / run_cfg.model.name / run_cfg.stage.run_name
    )
    probe = probe_hardware(temp_dir=resolved_work, drive_dir=resolved_drive)

    overrides_given = any(
        val is not None
        for val in (host_ram_gb, gpu_vram_gb, temp_disk_free_gb, drive_free_gb)
    )
    eff_ram = probe.host_ram_gb if host_ram_gb is None else host_ram_gb
    eff_vram = probe.gpu_vram_gb if gpu_vram_gb is None else gpu_vram_gb
    eff_temp = probe.temp_disk_free_gb if temp_disk_free_gb is None else temp_disk_free_gb
    eff_drive = (
        (probe.drive_free_gb if probe.drive_free_gb is not None else 0.0)
        if drive_free_gb is None
        else drive_free_gb
    )

    if (
        dry_run_preflight
        and work_dir is None
        and drive_dir is None
        and output_dir is None
        and not Path("/content").exists()
    ):
        same_filesystem = False
    else:
        same_filesystem = _paths_on_same_filesystem(resolved_work, target_export)

    plan = compute_staged_export_requirements(cfg_export, same_filesystem=same_filesystem)
    resource_passed = True
    resource_error: str | None = None
    try:
        plan = check_export_resources(
            host_ram_gb=eff_ram,
            gpu_vram_gb=eff_vram,
            temp_disk_free_gb=eff_temp,
            drive_free_gb=eff_drive,
            cfg=cfg_export,
            same_filesystem=same_filesystem,
        )
    except ResourcePreflightError as exc:
        resource_passed = False
        resource_error = str(exc)
        if not dry_run_preflight or enforce_resources or overrides_given:
            typer.echo(f"Export resource preflight failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    if dry_run_preflight:
        typer.echo(
            json.dumps(
                {
                    "dry_run": True,
                    "same_filesystem": same_filesystem,
                    "resource_check_passed": resource_passed,
                    "resource_error": resource_error,
                    "probe": {
                        "gpu_name": probe.gpu_name,
                        "gpu_vram_gb": eff_vram,
                        "host_ram_gb": eff_ram,
                        "temp_disk_free_gb": eff_temp,
                        "drive_free_gb": probe.drive_free_gb if drive_free_gb is None else eff_drive,
                    },
                    "plan": plan.model_dump(),
                },
                indent=2,
            )
        )
        return

    resolved_adapter = adapter_dir
    if resolved_adapter is None:
        resolved_adapter = resolve_and_verify_checkpoint(
            drive_run_dir=resolved_drive / "checkpoints" / run_cfg.model.name / run_cfg.stage.run_name,
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=_compute_config_sha256(run_cfg),
            expected_dataset_sha256=resolved_dataset_sha256,
        )
    if resolved_adapter is None or base_model_dir is None:
        typer.echo(
            "Export requires both --base-model-dir and a verified --adapter-dir (or verified Drive checkpoint).",
            err=True,
        )
        raise typer.Exit(code=1)

    target_merged = merged_dir or (resolved_work / "merged_bf16")
    drive_merged_dir = target_export / "merged_bf16"
    source_merged_manifest: dict[str, Any] | None = None

    try:
        merge_res = merge_lora_preserving_multimodal(
            base_model_dir=base_model_dir,
            adapter_dir=resolved_adapter,
            output_dir=target_merged,
        )
        source_merged_manifest = build_directory_integrity_manifest(target_merged)
        if target_merged.resolve() != drive_merged_dir.resolve():
            drive_merge_res = _sync_verified_merged_dir_to_drive(target_merged, drive_merged_dir)
        else:
            write_directory_integrity_manifest(drive_merged_dir, source_merged_manifest)
            verify_merged_manifest_file(
                drive_merged_dir,
                expected_manifest=source_merged_manifest,
            )
            drive_merge_res = merge_res
    except MergeVerificationError as exc:
        typer.echo(f"Multimodal merge verification failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.echo(f"Failed syncing verified merged_bf16 to Drive: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if merge_only:
        typer.echo(
            json.dumps(
                {
                    "status": "merged_only",
                    "merged_verification": drive_merge_res.model_dump(),
                    "merged_dir": str(drive_merged_dir),
                },
                indent=2,
            )
        )
        return

    if llama_cpp_dir is None:
        typer.echo(
            "Multimodal BF16 merge verified, but GGUF + mmproj conversion requires --llama-cpp-dir "
            "(or pass --merge-only to stop after BF16 merge verification).",
            err=True,
        )
        raise typer.Exit(code=1)

    converter = None
    export_succeeded = False
    try:
        converter = _LlamaCppConverter(
            llama_cpp_dir=llama_cpp_dir,
            staging_dir=resolved_work / "gguf_staging",
        )
        raw_report = export_gguf_and_mmproj(
            merged_dir=target_merged,
            output_dir=target_export,
            cfg=cfg_export,
            converter=converter,
            smoke_results=None,
            report_path=None,
        )
        export_report = raw_report.model_copy(update={"merged_dir": str(drive_merged_dir)})
        report_file = target_export / "export_report.json"
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(
            json.dumps(export_report.model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )
        export_succeeded = True
    except Exception as exc:
        typer.echo(f"GGUF export failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        if cfg_export.cleanup_intermediates:
            if converter is not None and hasattr(converter, "cleanup_intermediates"):
                converter.cleanup_intermediates()

    if (
        cfg_export.cleanup_intermediates
        and export_succeeded
        and merged_dir is None
        and target_merged.resolve() != drive_merged_dir.resolve()
        and target_merged.exists()
    ):
        try:
            verify_merged_manifest_file(
                drive_merged_dir,
                expected_manifest=source_merged_manifest,
            )
            verify_merged_multimodal_dir(drive_merged_dir)
        except Exception as exc:
            typer.echo(
                "Refusing to delete local merged_bf16 because published Drive merged_bf16 "
                f"integrity verification failed: {exc}",
                err=True,
            )
            raise typer.Exit(code=1) from exc
        shutil.rmtree(target_merged, ignore_errors=True)

    typer.echo(
        json.dumps(
            {
                "status": "exported_pending_real_load_smoke",
                "merged_verification": drive_merge_res.model_dump(),
                "export_report": export_report.model_dump(),
            },
            indent=2,
        )
    )


@app.command("colab-launch")
def colab_launch_cmd(
    model: Path = typer.Option(_DEFAULT_MODEL, "--model", help="ModelConfig YAML path."),
    hardware: Path = typer.Option(_DEFAULT_HARDWARE, "--hardware", help="HardwareConfig YAML path."),
    storage: Path = typer.Option(_DEFAULT_STORAGE, "--storage", help="StorageConfig YAML path."),
    data: Path = typer.Option(_DEFAULT_DATA, "--data", help="DataMixConfig YAML path."),
    stage: Path = typer.Option(_DEFAULT_STAGE, "--stage", help="StageConfig YAML path."),
    session: str = typer.Option("aiinfra-qwen38", "--session", help="Colab CLI session name."),
    remote_cmd: str = typer.Option(
        "python -m aiinfra.cli preflight --data configs/data/smoke_local.yaml --stage configs/stages/sft_smoke.yaml",
        "--remote-cmd",
        help="Remote CLI command or .py/.ipynb script path.",
    ),
    colab_bin: str = typer.Option(
        "colab", "--colab-bin", help="Official google-colab-cli v0.8.0 binary path or name."
    ),
    high_mem: bool = typer.Option(False, "--high-mem", help="Request --high-mem in `colab new`."),
    drive_mount_path: str = typer.Option(
        "/content/drive", "--drive-mount-path", help="Drive mount target inside Colab VM."
    ),
    pins: Path = typer.Option(
        Path("configs/env/colab_train_pins.yaml"),
        "--pins",
        help="Pinned Colab CUDA dependency YAML.",
    ),
    repo_url: str = typer.Option(
        "https://github.com/Maximora-byte/AIInfra.git",
        "--repo-url",
        help="Git repository URL cloned on the Colab VM.",
    ),
    git_commit: str | None = typer.Option(
        None,
        "--git-commit",
        help="Immutable Git commit SHA checked out on Colab (defaults to local git HEAD 40-char SHA).",
    ),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--execute",
        help="Print single-shot commands safely (default) or execute them via colab-cli.",
    ),
) -> None:
    """Build or run single-shot `google-colab-cli v0.8.0` (`new` -> `drivemount` -> `install` -> `exec`) commands."""
    try:
        run_cfg = _load_run_cfg_from_flags(
            model=model,
            hardware=hardware,
            storage=storage,
            data=data,
            stage=stage,
        )
        assert_verified_for_live_run(run_cfg, check_model=True, check_data=True)
        resolved_commit = (
            git_commit.strip() if git_commit is not None else _resolve_local_git_head_sha()
        )
        if not re.fullmatch(IMMUTABLE_SHA_RE, resolved_commit):
            raise ValueError(
                f"--git-commit must be an immutable lowercase hex SHA matching {IMMUTABLE_SHA_RE}; "
                f"got {resolved_commit!r}"
            )
        remote_work_dir = run_cfg.storage.temp_work_root
        commands = build_colab_cli_commands(
            gpu=run_cfg.hardware.gpu_type,
            session=session,
            drive_mount_path=drive_mount_path,
            remote_python_cmd=remote_cmd,
            colab_bin=colab_bin,
            high_mem=high_mem,
            max_retries=DEFAULT_MAX_RETRIES,
            pins_path=_resolve_repo_path(pins),
            repo_url=repo_url,
            git_commit=resolved_commit,
            work_dir=remote_work_dir,
        )
        exec_stdin = (
            None
            if remote_cmd.strip().endswith((".py", ".ipynb"))
            else build_remote_exec_stdin(
                remote_cmd,
                repo_url=repo_url,
                git_commit=resolved_commit,
                work_dir=remote_work_dir,
            )
        )
    except Exception as exc:
        typer.echo(f"colab-launch failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    payload = {
        "mode": "dry_run" if dry_run else "execute",
        "max_retries": DEFAULT_MAX_RETRIES,
        "repo_url": repo_url.strip(),
        "git_commit": resolved_commit,
        "work_dir": remote_work_dir,
        "commands": commands,
        "command_strings": [shlex.join(cmd) for cmd in commands],
        "exec_stdin": exec_stdin,
    }
    typer.echo(json.dumps(payload, indent=2))
    if dry_run:
        return

    resolved_bin = shutil.which(colab_bin) or (colab_bin if Path(colab_bin).is_file() else None)
    if resolved_bin is None:
        typer.echo(
            f"Colab CLI binary {colab_bin!r} not found on PATH; cannot execute.",
            err=True,
        )
        raise typer.Exit(code=1)

    for cmd in commands:
        stdin_data = (
            exec_stdin
            if (len(cmd) >= 2 and cmd[1] == "exec" and exec_stdin is not None)
            else None
        )
        proc = subprocess.run(cmd, input=stdin_data, text=True, check=False)
        if proc.returncode != 0:
            typer.echo(
                f"Single-shot command {shlex.join(cmd)!r} exited with {proc.returncode}. "
                "Aggressive retries are disabled; on 503 Service Unavailable switch to notebooks/colab_runner.ipynb.",
                err=True,
            )
            raise typer.Exit(code=proc.returncode)


@app.command("generate-notebook")
def generate_notebook_cmd(
    output: Path = typer.Option(
        Path("notebooks/colab_runner.ipynb"),
        "--output",
        help="Destination path for thin Colab runner notebook.",
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Check whether existing notebook matches generator without modifying it (exits non-zero on drift).",
    ),
) -> None:
    """Deterministically regenerate `notebooks/colab_runner.ipynb` or check for drift."""
    resolved_out = _resolve_repo_path(output) if check else output
    if check:
        if not resolved_out.is_file():
            typer.echo(
                json.dumps({"status": "missing", "path": str(resolved_out)}, indent=2)
            )
            raise typer.Exit(code=1)
        if not _check_notebook_sync(resolved_out):
            typer.echo(
                json.dumps({"status": "drift_detected", "path": str(resolved_out)}, indent=2)
            )
            raise typer.Exit(code=1)
        typer.echo(json.dumps({"status": "in_sync", "path": str(resolved_out)}, indent=2))
        return

    written = generate_colab_notebook(output)
    typer.echo(json.dumps({"status": "generated", "path": str(written)}, indent=2))


if __name__ == "__main__":
    app()
