"""Reproducible run manifest recording Git state, model pins, LoRA coverage, and env separation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel

from aiinfra.config_schema import ColabTrainPinsConfig, RunConfig, load_yaml_model

_TRACKED_LOCAL_PACKAGES: tuple[str, ...] = (
    "aiinfra",
    "torch",
    "pydantic",
    "pyyaml",
    "typer",
    "pillow",
    "numpy",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
    "safetensors",
    "huggingface-hub",
    "unsloth",
    "unsloth_zoo",
)


class RunManifest(BaseModel):
    """Immutable run provenance manifest separating local env from Colab CUDA pins."""

    run_id: str
    created_at: str
    git_remote: str | None
    git_commit: str
    git_dirty: bool
    model_repo: str
    model_revision: str
    model_revision_verified: bool
    backend: str
    precision: str
    lora_target_modules_matched: list[str]
    trainable_param_count: int
    total_param_count: int
    gpu_info: dict[str, Any]
    local_packages: dict[str, str]
    colab_pins_ref: dict[str, Any]
    resolved_config_sha256: str
    dataset_manifest_sha256: str | None = None
    tokens_trained: int | None = None
    verification_level: Literal["cpu_micro_test", "colab_gpu_run", "mock_only"]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _default_repo_root() -> Path:
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / ".git").exists():
        return candidate
    return Path.cwd()


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _collect_git_metadata(repo_root: Path) -> tuple[str | None, str, bool]:
    inside = _run_git(repo_root, "rev-parse", "--is-inside-work-tree")
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return None, "unknown", False

    head = _run_git(repo_root, "rev-parse", "HEAD")
    git_commit = head.stdout.strip() if head.returncode == 0 and head.stdout.strip() else "unknown"

    status = _run_git(repo_root, "status", "--porcelain")
    git_dirty = bool(status.stdout.strip()) if status.returncode == 0 else False

    remote_proc = _run_git(repo_root, "remote", "get-url", "origin")
    git_remote: str | None = (
        remote_proc.stdout.strip()
        if remote_proc.returncode == 0 and remote_proc.stdout.strip()
        else None
    )
    if git_remote is None:
        remotes = _run_git(repo_root, "remote")
        if remotes.returncode == 0 and remotes.stdout.strip():
            first_remote = remotes.stdout.strip().splitlines()[0].strip()
            if first_remote:
                url_proc = _run_git(repo_root, "remote", "get-url", first_remote)
                if url_proc.returncode == 0 and url_proc.stdout.strip():
                    git_remote = url_proc.stdout.strip()

    return git_remote, git_commit, git_dirty


def _collect_local_packages() -> dict[str, str]:
    installed: dict[str, str] = {}
    for pkg in _TRACKED_LOCAL_PACKAGES:
        try:
            installed[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return installed


def _collect_colab_pins_ref(repo_root: Path, colab_pins_path: Path | None) -> dict[str, Any]:
    candidates: list[Path] = []
    if colab_pins_path is not None:
        candidates.append(Path(colab_pins_path))
    else:
        candidates.append(repo_root / "configs" / "env" / "colab_train_pins.yaml")
        candidates.append(_default_repo_root() / "configs" / "env" / "colab_train_pins.yaml")

    for candidate in candidates:
        if candidate.is_file():
            pins = load_yaml_model(candidate, ColabTrainPinsConfig)
            return {
                "path": str(candidate),
                "sha256": _sha256_bytes(candidate.read_bytes()),
                "python_version": pins.python_version,
                "packages": dict(pins.packages),
            }

    return {"path": str(colab_pins_path) if colab_pins_path else None, "packages": {}}


def _probe_gpu_info() -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        return {
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "vram_gb": None,
        }

    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "device_count": int(torch.cuda.device_count()),
        "device_name": str(props.name),
        "vram_gb": round(float(props.total_memory) / (1024**3), 2),
    }


def build_run_manifest(
    run_id: str,
    config: RunConfig,
    lora_target_modules_matched: list[str],
    trainable_param_count: int,
    total_param_count: int,
    verification_level: Literal["cpu_micro_test", "colab_gpu_run", "mock_only"],
    repo_root: Path | None = None,
    colab_pins_path: Path | None = None,
    dataset_manifest_path: Path | None = None,
    dataset_manifest_sha256: str | None = None,
    gpu_info: dict[str, Any] | None = None,
    tokens_trained: int | None = None,
) -> RunManifest:
    """Build a complete RunManifest capturing Git state, resolved config hash, and env separation."""
    resolved_root = Path(repo_root) if repo_root is not None else _default_repo_root()
    git_remote, git_commit, git_dirty = _collect_git_metadata(resolved_root)

    canonical_config_json = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    resolved_config_sha256 = _sha256_bytes(canonical_config_json)

    ds_sha = dataset_manifest_sha256
    if ds_sha is None and dataset_manifest_path is not None:
        ds_path = Path(dataset_manifest_path)
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {ds_path}")
        ds_sha = _sha256_bytes(ds_path.read_bytes())

    return RunManifest(
        run_id=run_id,
        created_at=datetime.now(UTC).isoformat(),
        git_remote=git_remote,
        git_commit=git_commit,
        git_dirty=git_dirty,
        model_repo=config.model.repo_id,
        model_revision=config.model.revision,
        model_revision_verified=config.model.revision_verified,
        backend=config.model.backend,
        precision=config.hardware.precision,
        lora_target_modules_matched=list(lora_target_modules_matched),
        trainable_param_count=trainable_param_count,
        total_param_count=total_param_count,
        gpu_info=dict(gpu_info) if gpu_info is not None else _probe_gpu_info(),
        local_packages=_collect_local_packages(),
        colab_pins_ref=_collect_colab_pins_ref(resolved_root, colab_pins_path),
        resolved_config_sha256=resolved_config_sha256,
        dataset_manifest_sha256=ds_sha,
        tokens_trained=tokens_trained,
        verification_level=verification_level,
    )


def write_run_manifest(manifest: RunManifest, path: Path) -> Path:
    """Atomically write `RunManifest` JSON to `path`."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump_json(indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest
