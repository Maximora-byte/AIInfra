"""Multimodal BF16 LoRA merge and strict tensor-index + processor verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import struct
import tempfile
from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MERGED_MANIFEST_FILENAME = "merged_manifest.json"
_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024

_SAFETENSORS_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_directory_integrity_manifest(
    root: Path,
    *,
    exclude_files: Collection[str] = (MERGED_MANIFEST_FILENAME,),
) -> dict[str, Any]:
    """Compute per-file relative path, exact size_bytes, and sha256 for a merged checkpoint dir."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise MergeVerificationError(f"Merged directory does not exist: {root_path}")

    excluded = {str(name).replace("\\", "/") for name in exclude_files}
    files_size_bytes: dict[str, int] = {}
    files_sha256: dict[str, str] = {}
    for file_path in sorted(p for p in root_path.rglob("*") if p.is_file()):
        rel_path = file_path.relative_to(root_path).as_posix()
        if rel_path in excluded:
            continue
        files_size_bytes[rel_path] = file_path.stat().st_size
        files_sha256[rel_path] = _sha256_file(file_path)

    if not files_size_bytes:
        raise MergeVerificationError(f"Merged directory contains no verifiable files: {root_path}")

    return {
        "files_size_bytes": dict(sorted(files_size_bytes.items())),
        "files_sha256": dict(sorted(files_sha256.items())),
        "total_bytes": sum(files_size_bytes.values()),
        "file_count": len(files_size_bytes),
        "verified_at": datetime.now(UTC).isoformat(),
    }


def verify_directory_integrity_manifest(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    exclude_files: Collection[str] = (MERGED_MANIFEST_FILENAME,),
) -> dict[str, Any]:
    """Verify every file under `root` matches `manifest`'s exact size_bytes and sha256."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise MergeVerificationError(f"Target directory does not exist: {root_path}")

    expected_sizes = manifest.get("files_size_bytes")
    expected_hashes = manifest.get("files_sha256")
    if (
        not isinstance(expected_sizes, Mapping)
        or not isinstance(expected_hashes, Mapping)
        or not expected_sizes
        or not expected_hashes
    ):
        raise MergeVerificationError(
            f"Invalid integrity manifest for {root_path}: missing non-empty files_size_bytes/files_sha256"
        )
    if set(expected_sizes.keys()) != set(expected_hashes.keys()):
        raise MergeVerificationError(
            f"Invalid integrity manifest for {root_path}: files_size_bytes and files_sha256 key sets differ"
        )
    computed_expected_total = 0
    for rel, size_val in expected_sizes.items():
        if isinstance(size_val, bool) or not isinstance(size_val, int) or size_val < 0:
            raise MergeVerificationError(
                f"Invalid file size entry for {rel!r} in integrity manifest: {size_val!r}"
            )
        hash_val = expected_hashes[rel]
        if not isinstance(hash_val, str) or not hash_val.strip():
            raise MergeVerificationError(
                f"Invalid SHA256 entry for {rel!r} in integrity manifest: {hash_val!r}"
            )
        computed_expected_total += size_val
    expected_total = manifest.get("total_bytes")
    if expected_total is not None:
        if isinstance(expected_total, bool) or not isinstance(expected_total, int):
            raise MergeVerificationError(
                f"Invalid total_bytes in integrity manifest for {root_path}: {expected_total!r}"
            )
        if expected_total != computed_expected_total:
            raise MergeVerificationError(
                f"Integrity manifest total_bytes mismatch for {root_path}: "
                f"manifest={expected_total}, sum={computed_expected_total}"
            )

    actual_manifest = build_directory_integrity_manifest(root_path, exclude_files=exclude_files)
    actual_sizes: dict[str, int] = actual_manifest["files_size_bytes"]
    actual_hashes: dict[str, str] = actual_manifest["files_sha256"]

    expected_keys = set(expected_sizes.keys())
    actual_keys = set(actual_sizes.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    size_mismatched = sorted(
        key
        for key in expected_keys & actual_keys
        if actual_sizes[key] != expected_sizes[key]
    )
    sha256_mismatched = sorted(
        key
        for key in expected_keys & actual_keys
        if actual_hashes[key] != expected_hashes[key]
    )
    if missing or extra or size_mismatched or sha256_mismatched:
        raise MergeVerificationError(
            f"Byte-level integrity verification failed for {root_path}: "
            f"missing={missing}, extra={extra}, "
            f"size_mismatched={size_mismatched}, sha256_mismatched={sha256_mismatched}"
        )
    return actual_manifest


def write_directory_integrity_manifest(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    filename: str = MERGED_MANIFEST_FILENAME,
) -> Path:
    """Atomically write `merged_manifest.json` inside `root` with fsync."""
    manifest_path = Path(root) / filename
    payload = {
        "files_size_bytes": dict(sorted(manifest["files_size_bytes"].items())),
        "files_sha256": dict(sorted(manifest["files_sha256"].items())),
        "total_bytes": int(manifest["total_bytes"]),
        "file_count": int(manifest.get("file_count", len(manifest["files_size_bytes"]))),
        "verified_at": str(manifest.get("verified_at") or datetime.now(UTC).isoformat()),
    }
    _atomic_write_json(manifest_path, payload)
    return manifest_path


def verify_merged_manifest_file(
    merged_dir: Path,
    *,
    expected_manifest: Mapping[str, Any] | None = None,
    filename: str = MERGED_MANIFEST_FILENAME,
) -> dict[str, Any]:
    """Load `merged_manifest.json` from `merged_dir` and verify every file's size & SHA256."""
    root_path = Path(merged_dir)
    manifest_path = root_path / filename
    loaded = _read_json_dict(manifest_path, filename)
    verify_directory_integrity_manifest(root_path, loaded, exclude_files=(filename,))
    if expected_manifest is not None:
        if (
            loaded.get("files_size_bytes") != expected_manifest.get("files_size_bytes")
            or loaded.get("files_sha256") != expected_manifest.get("files_sha256")
            or loaded.get("total_bytes") != expected_manifest.get("total_bytes")
        ):
            raise MergeVerificationError(
                f"Published {filename} in {root_path} does not match expected source manifest"
            )
    return loaded


def _read_safetensors_header_keys(path: Path) -> list[str]:
    if not path.is_file():
        raise MergeVerificationError(f"Missing safetensors file: {path}")
    try:
        st = path.stat()
    except OSError as exc:
        raise MergeVerificationError(f"Unable to stat safetensors file {path}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise MergeVerificationError(f"Safetensors path is not a regular file: {path}")
    file_size = st.st_size
    if file_size == 0:
        raise MergeVerificationError(f"Corrupt safetensors file (0-byte empty file): {path}")
    if file_size < 8:
        raise MergeVerificationError(
            f"Corrupt safetensors file (too small: {file_size} bytes): {path}"
        )

    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise MergeVerificationError(f"Unable to read safetensors header length: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise MergeVerificationError(
                f"Invalid safetensors header length ({header_len}) for file size {file_size} in {path}"
            )
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise MergeVerificationError(
                f"Truncated safetensors header in {path}: expected {header_len} bytes, got {len(header_bytes)}"
            )

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MergeVerificationError(f"Corrupt safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise MergeVerificationError(f"Invalid safetensors header structure in {path}")

    data_section_size = file_size - 8 - header_len
    tensor_keys: list[str] = []
    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict):
                raise MergeVerificationError(
                    f"Invalid safetensors __metadata__ entry in {path}: expected object"
                )
            continue
        if not isinstance(key, str) or not key:
            raise MergeVerificationError(f"Invalid tensor name in safetensors header ({path}): {key!r}")
        if not isinstance(entry, dict):
            raise MergeVerificationError(
                f"Invalid safetensors tensor metadata for {key!r} in {path}: expected object"
            )
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or not dtype.strip():
            raise MergeVerificationError(
                f"Invalid or missing dtype for tensor {key!r} in {path}: {dtype!r}"
            )
        if (
            not isinstance(shape, list)
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape)
        ):
            raise MergeVerificationError(
                f"Invalid or missing shape for tensor {key!r} in {path}: {shape!r}"
            )
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(val, bool) or not isinstance(val, int) for val in offsets)
        ):
            raise MergeVerificationError(
                f"Invalid or missing data_offsets for tensor {key!r} in {path}: {offsets!r}"
            )
        start, end = offsets
        if start < 0 or end < start or end > data_section_size:
            raise MergeVerificationError(
                f"Truncated or corrupt safetensors data_offsets [{start}, {end}] for tensor {key!r} "
                f"in {path} (available data bytes: {data_section_size})"
            )
        dtype_size = _SAFETENSORS_DTYPE_SIZES.get(dtype)
        if dtype_size is not None:
            expected_nbytes = math.prod(shape) * dtype_size
            if (end - start) != expected_nbytes:
                raise MergeVerificationError(
                    f"Corrupt safetensors tensor byte length for {key!r} in {path}: "
                    f"data_offsets span {end - start} bytes, expected {expected_nbytes} "
                    f"for dtype={dtype} shape={shape}"
                )
        tensor_keys.append(key)

    return sorted(tensor_keys)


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
        expected_keys_by_shard: dict[str, set[str]] = {}
        for tensor_key, shard in weight_map.items():
            if not isinstance(tensor_key, str) or not tensor_key.strip() or not isinstance(shard, str):
                raise MergeVerificationError(
                    f"Invalid weight_map entry in {index_path}: {tensor_key!r} -> {shard!r}"
                )
            expected_keys_by_shard.setdefault(shard, set()).add(tensor_key)
        shard_names = sorted(expected_keys_by_shard.keys())
        resolved_shards: dict[str, Path] = {}
        missing_shards: list[str] = []
        for shard_name in shard_names:
            shard_path = _resolve_shard_inside_dir(merged_path, shard_name)
            resolved_shards[shard_name] = shard_path
            if not shard_path.is_file():
                missing_shards.append(shard_name)
        if missing_shards:
            raise MergeVerificationError(
                f"Referenced weight shard file(s) missing on disk in {merged_path}: {missing_shards}"
            )
        for shard_name in shard_names:
            shard_path = resolved_shards[shard_name]
            actual_shard_keys = set(_read_safetensors_header_keys(shard_path))
            missing_in_shard = sorted(expected_keys_by_shard[shard_name] - actual_shard_keys)
            if missing_in_shard:
                raise MergeVerificationError(
                    f"Safetensors shard {shard_name} in {merged_path} is missing tensor(s) "
                    f"declared in model.safetensors.index.json: {missing_in_shard}"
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
