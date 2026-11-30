"""Immutable Google Drive checkpoint snapshots with SHA256 verification and fallback restore."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aiinfra.training.sft import ADAPTER_WEIGHT_CANDIDATES

CHECKPOINT_META_FILENAME = "checkpoint_meta.json"
LATEST_VERIFIED_FILENAME = "latest_verified.json"
_SNAPSHOT_DIR_PATTERN = re.compile(r"^checkpoint-(\d+)$")

FULL_MODEL_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*-of-*.safetensors",
    "model-*.safetensors",
    "model.bin",
    "model.bin.index.json",
    "model-*.bin",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "pytorch_model-*-of-*.bin",
    "pytorch_model-*.bin",
    "pytorch_model.safetensors",
    "pytorch_model.safetensors.index.json",
    "consolidated*.safetensors",
    "consolidated*.pth",
)

REQUIRED_TRAINER_STATE_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)


class CheckpointVerificationError(RuntimeError):
    """Raised when checkpoint identity, required Trainer state, or SHA256 verification fails."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _matches_forbidden_full_model(filename: str) -> bool:
    lowered = filename.lower()
    return any(fnmatch.fnmatch(lowered, pattern.lower()) for pattern in FULL_MODEL_FORBIDDEN_PATTERNS)


def verify_adapter_only_checkpoint(ckpt_dir: Path) -> dict[str, str]:
    """Validate adapter-only checkpoint identity and full Trainer state, returning `{rel_path: sha256}`."""
    root = Path(ckpt_dir)
    if not root.is_dir():
        raise CheckpointVerificationError(f"Checkpoint directory does not exist: {root}")

    all_files = sorted(path for path in root.rglob("*") if path.is_file())
    forbidden = [
        path.relative_to(root).as_posix()
        for path in all_files
        if _matches_forbidden_full_model(path.name)
    ]
    if forbidden:
        raise CheckpointVerificationError(
            "Checkpoint contains forbidden full base-model weight files (must be LoRA adapter only): "
            f"{forbidden}"
        )

    missing = [name for name in REQUIRED_TRAINER_STATE_FILES if not (root / name).is_file()]
    if not any((root / candidate).is_file() for candidate in ADAPTER_WEIGHT_CANDIDATES):
        missing.append("adapter_model.safetensors (or .bin/.pt)")
    if missing:
        raise CheckpointVerificationError(
            f"Checkpoint {root} is missing required LoRA/Trainer state files: {missing}"
        )

    hashes: dict[str, str] = {}
    for file_path in all_files:
        rel_path = file_path.relative_to(root).as_posix()
        if rel_path == CHECKPOINT_META_FILENAME:
            continue
        hashes[rel_path] = _sha256_file(file_path)
    return hashes


def _build_pointer_payload(
    *,
    step: int,
    snapshot_dir: Path,
    base_repo_id: str,
    base_revision: str,
    config_sha256: str,
    dataset_sha256: str,
    files_sha256: dict[str, str],
) -> dict[str, Any]:
    return {
        "step": step,
        "checkpoint_dir": snapshot_dir.name,
        "checkpoint_path": str(snapshot_dir),
        "base_repo_id": base_repo_id,
        "base_revision": base_revision,
        "config_sha256": config_sha256,
        "dataset_sha256": dataset_sha256,
        "weight_identity": "lora_adapter_only",
        "files_sha256": dict(sorted(files_sha256.items())),
        "updated_at": datetime.now(UTC).isoformat(),
    }


def sync_checkpoint_to_drive(
    local_ckpt_dir: Path,
    drive_run_dir: Path,
    base_repo_id: str,
    base_revision: str,
    config_sha256: str,
    dataset_sha256: str,
    step: int,
    copy_hook: Callable[[Path, Path], None] | None = None,
) -> Path:
    """Verify, stage, re-hash, atomically publish immutable `checkpoint-<step>`, and update index."""
    if step < 0:
        raise CheckpointVerificationError(f"step must be >= 0, got {step}")
    for field_name, field_val in (
        ("base_repo_id", base_repo_id),
        ("base_revision", base_revision),
        ("config_sha256", config_sha256),
        ("dataset_sha256", dataset_sha256),
    ):
        if not isinstance(field_val, str) or not field_val.strip():
            raise CheckpointVerificationError(f"{field_name} must be a non-empty string")

    source_dir = Path(local_ckpt_dir)
    source_hashes = verify_adapter_only_checkpoint(source_dir)

    run_dir = Path(drive_run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    target_snapshot = run_dir / f"checkpoint-{step}"
    quarantine_needed = False
    if target_snapshot.exists():
        existing_meta = _verify_drive_snapshot(
            target_snapshot,
            expected_base_revision=base_revision,
            expected_config_sha256=config_sha256,
            expected_dataset_sha256=dataset_sha256,
        )
        if existing_meta is not None or _is_internally_valid_drive_snapshot(target_snapshot):
            raise CheckpointVerificationError(
                f"Refusing to overwrite immutable Drive snapshot: {target_snapshot}"
            )
        quarantine_needed = True

    staging_dir = run_dir / f".staging-{step}"
    shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        if copy_hook is not None:
            copy_hook(source_dir, staging_dir)
        else:
            shutil.copytree(source_dir, staging_dir, dirs_exist_ok=True)

        staged_hashes = verify_adapter_only_checkpoint(staging_dir)
        if staged_hashes != source_hashes:
            missing_keys = sorted(set(source_hashes) - set(staged_hashes))
            extra_keys = sorted(set(staged_hashes) - set(source_hashes))
            mismatched = sorted(
                key
                for key in set(source_hashes) & set(staged_hashes)
                if source_hashes[key] != staged_hashes[key]
            )
            raise CheckpointVerificationError(
                f"SHA256 verification failed after copying checkpoint-{step} to staging: "
                f"missing={missing_keys}, extra={extra_keys}, mismatched={mismatched}"
            )

        meta_payload = {
            "step": step,
            "base_repo_id": base_repo_id,
            "base_revision": base_revision,
            "config_sha256": config_sha256,
            "dataset_sha256": dataset_sha256,
            "weight_identity": "lora_adapter_only",
            "files_sha256": staged_hashes,
            "created_at": datetime.now(UTC).isoformat(),
        }
        meta_path = staging_dir / CHECKPOINT_META_FILENAME
        with meta_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(meta_payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        if quarantine_needed and target_snapshot.exists():
            utc_ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
            quarantine_dir = run_dir / f"corrupt-checkpoint-{step}-{utc_ts}"
            suffix_idx = 0
            while quarantine_dir.exists():
                suffix_idx += 1
                quarantine_dir = run_dir / f"corrupt-checkpoint-{step}-{utc_ts}-{suffix_idx}"
            target_snapshot.rename(quarantine_dir)

        staging_dir.rename(target_snapshot)
    except Exception as exc:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if isinstance(exc, CheckpointVerificationError):
            raise
        raise CheckpointVerificationError(
            f"Failed syncing checkpoint-{step} to {target_snapshot}: {exc}"
        ) from exc

    pointer_payload = _build_pointer_payload(
        step=step,
        snapshot_dir=target_snapshot,
        base_repo_id=base_repo_id,
        base_revision=base_revision,
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        files_sha256=staged_hashes,
    )
    _atomic_write_json(run_dir / LATEST_VERIFIED_FILENAME, pointer_payload)
    return target_snapshot


def _is_internally_valid_drive_snapshot(snapshot_dir: Path) -> bool:
    """Return True if `snapshot_dir` is an internally intact, SHA256-verified snapshot."""
    if not snapshot_dir.is_dir():
        return False
    meta_path = snapshot_dir / CHECKPOINT_META_FILENAME
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(meta, dict):
        return False
    base_rev = meta.get("base_revision")
    cfg_sha = meta.get("config_sha256")
    ds_sha = meta.get("dataset_sha256")
    if not all(isinstance(v, str) and v.strip() for v in (base_rev, cfg_sha, ds_sha)):
        return False
    return (
        _verify_drive_snapshot(
            snapshot_dir,
            expected_base_revision=base_rev,
            expected_config_sha256=cfg_sha,
            expected_dataset_sha256=ds_sha,
        )
        is not None
    )


def _verify_drive_snapshot(
    snapshot_dir: Path,
    expected_base_revision: str,
    expected_config_sha256: str,
    expected_dataset_sha256: str,
) -> dict[str, Any] | None:
    if not snapshot_dir.is_dir():
        return None
    meta_path = snapshot_dir / CHECKPOINT_META_FILENAME
    if not meta_path.is_file():
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(meta, dict):
        return None
    if meta.get("weight_identity") != "lora_adapter_only":
        return None
    if meta.get("base_revision") != expected_base_revision:
        return None
    if meta.get("config_sha256") != expected_config_sha256:
        return None
    if meta.get("dataset_sha256") != expected_dataset_sha256:
        return None

    expected_files = meta.get("files_sha256")
    if not isinstance(expected_files, dict) or not expected_files:
        return None

    try:
        actual_hashes = verify_adapter_only_checkpoint(snapshot_dir)
    except (CheckpointVerificationError, OSError):
        return None

    if actual_hashes != expected_files:
        return None

    try:
        adapter_cfg = json.loads((snapshot_dir / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        isinstance(adapter_cfg, dict)
        and "base_model_revision" in adapter_cfg
        and adapter_cfg["base_model_revision"] != expected_base_revision
    ):
        return None

    return meta


def resolve_and_verify_checkpoint(
    drive_run_dir: Path,
    expected_base_revision: str,
    expected_config_sha256: str,
    expected_dataset_sha256: str,
) -> Path | None:
    """Resolve and re-verify latest compatible checkpoint, falling back across `checkpoint-*` snapshots."""
    run_dir = Path(drive_run_dir)
    if not run_dir.is_dir():
        return None

    pointer_path = run_dir / LATEST_VERIFIED_FILENAME
    candidates: list[tuple[int, Path]] = []
    for entry in run_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("corrupt-checkpoint-"):
            continue
        match = _SNAPSHOT_DIR_PATTERN.fullmatch(entry.name)
        if match is not None:
            candidates.append((int(match.group(1)), entry))
    candidates.sort(key=lambda item: item[0], reverse=True)
    max_step_on_disk = candidates[0][0] if candidates else -1

    failed_pointer_target: Path | None = None
    pointer_was_usable = False

    if pointer_path.is_file():
        try:
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pointer = None

        if isinstance(pointer, dict):
            ckpt_name = pointer.get("checkpoint_dir")
            if isinstance(ckpt_name, str):
                match = _SNAPSHOT_DIR_PATTERN.fullmatch(ckpt_name)
                if match is not None:
                    pointer_step = int(match.group(1))
                    candidate = run_dir / ckpt_name
                    if pointer_step >= max_step_on_disk:
                        meta = _verify_drive_snapshot(
                            candidate,
                            expected_base_revision=expected_base_revision,
                            expected_config_sha256=expected_config_sha256,
                            expected_dataset_sha256=expected_dataset_sha256,
                        )
                        if meta is not None:
                            pointer_was_usable = True
                            return candidate
                        failed_pointer_target = candidate

    for step, candidate in candidates:
        if failed_pointer_target is not None and candidate == failed_pointer_target:
            continue
        meta = _verify_drive_snapshot(
            candidate,
            expected_base_revision=expected_base_revision,
            expected_config_sha256=expected_config_sha256,
            expected_dataset_sha256=expected_dataset_sha256,
        )
        if meta is not None:
            if not pointer_was_usable:
                rebuilt = _build_pointer_payload(
                    step=step,
                    snapshot_dir=candidate,
                    base_repo_id=str(meta.get("base_repo_id", "")),
                    base_revision=expected_base_revision,
                    config_sha256=expected_config_sha256,
                    dataset_sha256=expected_dataset_sha256,
                    files_sha256=dict(meta["files_sha256"]),
                )
                try:
                    _atomic_write_json(pointer_path, rebuilt)
                except OSError:
                    pass
            return candidate

    return None
