"""Multimodal BF16 LoRA merge and strict tensor-index + processor verification."""

from __future__ import annotations

import json
import shutil
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024

_VISION_PREFIXES: tuple[str, ...] = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "merger.",
    "model.merger.",
    "mm_projector.",
    "model.mm_projector.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
)
_VISION_INFIXES: tuple[str, ...] = (
    ".visual.",
    ".vision_tower.",
    ".vision_model.",
    ".merger.",
    ".mm_projector.",
    ".multi_modal_projector.",
)
_LANGUAGE_PREFIXES: tuple[str, ...] = (
    "model.language_model.",
    "language_model.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
)
_LANGUAGE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.norm.weight",
    }
)

_MULTIMODAL_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
)


class MergeVerificationError(RuntimeError):
    """Raised when merged multimodal weights, shards, or processor/chat template files fail checks."""


class MergedWeightVerification(BaseModel):
    """Verification report proving both language and vision weights + processor are preserved."""

    merged_dir: str
    language_tensor_count: int
    vision_tensor_count: int
    shard_files_verified: list[str] = Field(default_factory=list)
    config_files_verified: list[str] = Field(default_factory=list)
    processor_preserved: bool
    reload_verified: bool


def _read_json_dict(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise MergeVerificationError(f"Missing required file {label}: {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MergeVerificationError(f"Failed to parse JSON in {label} ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise MergeVerificationError(
            f"Expected JSON object in {label} ({path}), got {type(parsed).__name__}"
        )
    return parsed


def _read_safetensors_header_keys(path: Path) -> list[str]:
    if not path.is_file():
        raise MergeVerificationError(f"Missing safetensors file: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise MergeVerificationError(f"Corrupt safetensors file (too small): {path}")

    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise MergeVerificationError(f"Unable to read safetensors header length: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise MergeVerificationError(
                f"Invalid safetensors header length ({header_len}) in {path}"
            )
        header_bytes = handle.read(header_len)

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MergeVerificationError(f"Corrupt safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise MergeVerificationError(f"Invalid safetensors header structure in {path}")

    return sorted(key for key in header.keys() if key != "__metadata__")


def _classify_tensor_key(key: str) -> Literal["vision", "language", "other"]:
    if key.startswith(_VISION_PREFIXES) or any(infix in key for infix in _VISION_INFIXES):
        return "vision"
    if key.startswith(_LANGUAGE_PREFIXES) or key in _LANGUAGE_EXACT_NAMES:
        return "language"
    return "other"


def _resolve_shard_inside_dir(root: Path, shard_name: str) -> Path:
    if not isinstance(shard_name, str) or not shard_name.strip():
        raise MergeVerificationError(f"Invalid empty shard filename in weight_map: {shard_name!r}")
    root_resolved = root.resolve()
    candidate = (root_resolved / shard_name).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise MergeVerificationError(
            f"Shard path escapes merged directory: {shard_name!r}"
        ) from exc
    return candidate


def _collect_tensor_keys_and_shards(merged_path: Path) -> tuple[list[str], list[str]]:
    index_path = merged_path / "model.safetensors.index.json"
    single_path = merged_path / "model.safetensors"

    if index_path.is_file():
        index_data = _read_json_dict(index_path, "model.safetensors.index.json")
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise MergeVerificationError(
                f"model.safetensors.index.json in {merged_path} has empty or invalid weight_map"
            )
        shard_values: list[str] = []
        for tensor_key, shard in weight_map.items():
            if not isinstance(tensor_key, str) or not isinstance(shard, str):
                raise MergeVerificationError(
                    f"Invalid weight_map entry in {index_path}: {tensor_key!r} -> {shard!r}"
                )
            shard_values.append(shard)
        shard_names = sorted(set(shard_values))
        missing_shards: list[str] = []
        for shard_name in shard_names:
            shard_path = _resolve_shard_inside_dir(merged_path, shard_name)
            if not shard_path.is_file():
                missing_shards.append(shard_name)
        if missing_shards:
            raise MergeVerificationError(
                f"Referenced weight shard file(s) missing on disk in {merged_path}: {missing_shards}"
            )
        return sorted(str(k) for k in weight_map.keys()), shard_names

    if single_path.is_file():
        tensor_keys = _read_safetensors_header_keys(single_path)
        return tensor_keys, ["model.safetensors"]

    raise MergeVerificationError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {merged_path}"
    )


def verify_merged_multimodal_dir(
    merged_dir: Path,
    reload_checker: Callable[[Path], bool] | None = None,
) -> MergedWeightVerification:
    """Verify merged BF16 dir preserves configs, chat template, shards, language & visual weights."""
    merged_path = Path(merged_dir)
    if not merged_path.is_dir():
        raise MergeVerificationError(f"Merged model directory does not exist: {merged_path}")

    verified_configs: list[str] = []
    _read_json_dict(merged_path / "config.json", "config.json")
    verified_configs.append("config.json")

    tok_cfg = _read_json_dict(merged_path / "tokenizer_config.json", "tokenizer_config.json")
    verified_configs.append("tokenizer_config.json")

    _read_json_dict(merged_path / "preprocessor_config.json", "preprocessor_config.json")
    verified_configs.append("preprocessor_config.json")

    jinja_path = merged_path / "chat_template.jinja"
    has_jinja_file = jinja_path.is_file() and bool(jinja_path.read_text(encoding="utf-8").strip())
    if has_jinja_file:
        verified_configs.append("chat_template.jinja")

    tok_template = tok_cfg.get("chat_template")
    has_tok_template = (
        isinstance(tok_template, str) and bool(tok_template.strip())
    ) or (isinstance(tok_template, list) and len(tok_template) > 0)

    if not (has_jinja_file or has_tok_template):
        raise MergeVerificationError(
            f"Missing chat_template.jinja and tokenizer_config.json['chat_template'] in {merged_path}"
        )

    tensor_keys, shard_files = _collect_tensor_keys_and_shards(merged_path)
    language_tensor_count = 0
    vision_tensor_count = 0
    for key in tensor_keys:
        kind = _classify_tensor_key(key)
        if kind == "vision":
            vision_tensor_count += 1
        elif kind == "language":
            language_tensor_count += 1

    if language_tensor_count == 0:
        raise MergeVerificationError(
            f"No language backbone tensor keys (model.language_model.* / model.layers.*) found in {merged_path}"
        )
    if vision_tensor_count == 0:
        raise MergeVerificationError(
            "No visual tower/projector tensor keys (visual.* / vision_tower.* / merger.*) found in "
            f"{merged_path}; refusing language-only merge even though preprocessor_config.json exists"
        )

    reload_verified = False
    if reload_checker is not None:
        try:
            reload_ok = bool(reload_checker(merged_path))
        except MergeVerificationError:
            raise
        except Exception as exc:
            raise MergeVerificationError(
                f"Merged multimodal reload verification raised error for {merged_path}: {exc}"
            ) from exc
        if not reload_ok:
            raise MergeVerificationError(
                f"Merged multimodal reload verification callback returned False for {merged_path}"
            )
        reload_verified = True

    return MergedWeightVerification(
        merged_dir=str(merged_path),
        language_tensor_count=language_tensor_count,
        vision_tensor_count=vision_tensor_count,
        shard_files_verified=shard_files,
        config_files_verified=sorted(verified_configs),
        processor_preserved=True,
        reload_verified=reload_verified,
    )


def _copy_missing_multimodal_configs(base_dir: Path, output_dir: Path) -> None:
    for filename in _MULTIMODAL_CONFIG_FILES:
        src = base_dir / filename
        dst = output_dir / filename
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)


def _real_peft_merge(base_model_dir: Path, adapter_dir: Path, output_dir: Path) -> None:
    try:
        import torch  # noqa: F401
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoProcessor,
        )
    except ImportError as exc:
        raise MergeVerificationError(
            "Real PEFT/Transformers merge requires optional [train] dependencies "
            "(transformers, peft, safetensors); provide `merge_fn` in offline tests."
        ) from exc

    auto_cls: Any = AutoModelForCausalLM
    try:
        from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]

        auto_cls = AutoModelForImageTextToText
    except ImportError:
        pass

    try:
        base_model = auto_cls.from_pretrained(
            str(base_model_dir),
            dtype="auto",
            low_cpu_mem_usage=True,
        )
    except TypeError:
        base_model = auto_cls.from_pretrained(
            str(base_model_dir),
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(output_dir), safe_serialization=True)

    processor = AutoProcessor.from_pretrained(str(base_model_dir))
    processor.save_pretrained(str(output_dir))


def merge_lora_preserving_multimodal(
    base_model_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    merge_fn: Callable[[Path, Path, Path], None] | None = None,
    reload_checker: Callable[[Path], bool] | None = None,
) -> MergedWeightVerification:
    """Merge LoRA adapter into base model, preserve processor/vision files, and verify merged dir."""
    base_path = Path(base_model_dir)
    adapter_path = Path(adapter_dir)
    out_path = Path(output_dir)

    if not base_path.is_dir():
        raise MergeVerificationError(f"Base model directory does not exist: {base_path}")
    if not adapter_path.is_dir():
        raise MergeVerificationError(f"LoRA adapter directory does not exist: {adapter_path}")

    out_path.mkdir(parents=True, exist_ok=True)
    if merge_fn is not None:
        merge_fn(base_path, adapter_path, out_path)
    else:
        _real_peft_merge(base_path, adapter_path, out_path)

    _copy_missing_multimodal_configs(base_path, out_path)
    return verify_merged_multimodal_dir(out_path, reload_checker=reload_checker)
