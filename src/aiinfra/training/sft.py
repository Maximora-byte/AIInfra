"""Resumable SFT runner, full-state checkpointing, and CPU micro-training verification loop."""

from __future__ import annotations

import json
import os
import random
import shutil
import struct
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel

from aiinfra.config_schema import RunConfig
from aiinfra.templates.collator import PreTokenizedSFTCollator
from aiinfra.templates.qwen38 import TokenizedExample, extract_text_tokenizer
from aiinfra.training.backends import (
    DELTANET_PROJECTION_NAMES,
    VISION_FORBIDDEN_SUBSTRINGS,
    LoRACoverageError,
    TrainingBackend,
    UnslothBackend,
    discover_language_lora_targets,
    extract_deltanet_layer_indices,
    get_backend,
    verify_trainable_parameters,
)
from aiinfra.training.manifest import build_run_manifest, write_run_manifest

ADAPTER_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "adapter_model.pt",
)
REQUIRED_STATE_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)
REQUIRED_CHECKPOINT_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)

_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
_SAFETENSORS_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    v: k for k, v in _TORCH_TO_SAFETENSORS_DTYPE.items()
}


class SftRunResult(BaseModel):
    """Structured result emitted by `run_sft` and `run_cpu_micro_sft`."""

    run_id: str
    global_step: int
    final_loss: float
    final_lr: float
    checkpoint_dirs: list[str]
    manifest_path: str
    resumed_from: str | None = None
    verification_level: str
    execution_mode: Literal["live", "offline_fixture"] = "live"
    tokens_trained: int = 0
    stopped_by_token_budget: bool = False


def _save_safetensors_file(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """Save tensors in HuggingFace `.safetensors` format with optional pure-Python fallback."""
    cpu_tensors: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor for adapter parameter {name!r}, got {type(tensor).__name__}"
            )
        cpu_tensors[name] = tensor.detach().contiguous().cpu()
    try:
        from safetensors.torch import save_file  # type: ignore[import-not-found]
    except ImportError:
        save_file = None

    if save_file is not None:
        save_file(cpu_tensors, str(path), metadata={"format": "pt"})
        return

    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    data_chunks: list[bytes] = []
    cursor = 0
    for name in sorted(cpu_tensors.keys()):
        tensor = cpu_tensors[name]
        dtype_tag = _TORCH_TO_SAFETENSORS_DTYPE.get(tensor.dtype)
        if dtype_tag is None:
            raise TypeError(f"Unsupported tensor dtype for safetensors serialization: {tensor.dtype}")
        if tensor.numel() == 0:
            raw = b""
        else:
            raw = bytes(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        end = cursor + len(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(tensor.shape),
            "data_offsets": [cursor, end],
        }
        data_chunks.append(raw)
        cursor = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in data_chunks:
            handle.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())


def _load_safetensors_file(path: Path) -> dict[str, torch.Tensor]:
    """Load tensors from `.safetensors` using `safetensors` if installed or pure-Python reader."""
    try:
        from safetensors.torch import load_file  # type: ignore[import-not-found]
    except ImportError:
        load_file = None

    if load_file is not None:
        return load_file(str(path), device="cpu")

    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"Corrupt safetensors file (too short): {path}")
    (header_len,) = struct.unpack("<Q", blob[:8])
    data_start = 8 + header_len
    if data_start > len(blob):
        raise ValueError(f"Corrupt safetensors header length in {path}")
    header = json.loads(blob[8:data_start].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {path}")

    data_buf = memoryview(blob)[data_start:]
    tensors: dict[str, torch.Tensor] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = _SAFETENSORS_TO_TORCH_DTYPE.get(meta["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported safetensors dtype {meta['dtype']!r} in {path}")
        shape = [int(dim) for dim in meta["shape"]]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        if end < start or end > len(data_buf):
            raise ValueError(f"Invalid tensor byte offsets [{start}, {end}] for {name!r} in {path}")
        if start == end:
            tensors[name] = torch.empty(shape, dtype=dtype)
        else:
            raw_mutable = bytearray(data_buf[start:end])
            tensors[name] = torch.frombuffer(raw_mutable, dtype=dtype).clone().reshape(shape)
    return tensors


def _write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def save_full_checkpoint(
    checkpoint_dir: Path,
    adapter_state: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    trainer_state: dict[str, Any],
    base_repo_id: str,
    base_revision: str,
) -> Path:
    """Atomically persist adapter weights, config, optimizer, scheduler, RNG, and trainer state."""
    dest_dir = Path(checkpoint_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest_dir.parent / f".{dest_dir.name}.staging-{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    backup_dir: Path | None = None
    try:
        merged_adapter_cfg = dict(adapter_config)
        merged_adapter_cfg.setdefault("base_model_name_or_path", base_repo_id)
        merged_adapter_cfg["base_model_revision"] = base_revision
        _write_json_file(tmp_dir / "adapter_config.json", merged_adapter_cfg)

        _save_safetensors_file(adapter_state, tmp_dir / "adapter_model.safetensors")

        torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
        sched_state = scheduler.state_dict() if scheduler is not None else {}
        torch.save(sched_state, tmp_dir / "scheduler.pt")
        torch.save(_capture_rng_state(), tmp_dir / "rng_state.pth")

        merged_trainer_state = dict(trainer_state)
        merged_trainer_state.setdefault("base_repo_id", base_repo_id)
        merged_trainer_state.setdefault("base_revision", base_revision)
        _write_json_file(tmp_dir / "trainer_state.json", merged_trainer_state)

        if dest_dir.exists():
            backup_dir = dest_dir.parent / f".{dest_dir.name}.backup-{uuid.uuid4().hex[:8]}"
            dest_dir.rename(backup_dir)
        tmp_dir.rename(dest_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dest_dir.exists():
            backup_dir.rename(dest_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

    return dest_dir


def _verify_checkpoint_files_present(ckpt_dir: Path) -> Path:
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")

    missing = [name for name in REQUIRED_STATE_FILES if not (ckpt_dir / name).is_file()]
    adapter_weight_path: Path | None = None
    for candidate in ADAPTER_WEIGHT_CANDIDATES:
        candidate_path = ckpt_dir / candidate
        if candidate_path.is_file():
            adapter_weight_path = candidate_path
            break
    if adapter_weight_path is None:
        missing.append("adapter_model.safetensors (or .bin/.pt)")
    if missing:
        raise FileNotFoundError(
            f"Incomplete checkpoint in {ckpt_dir}; missing required files: {missing}"
        )
    return adapter_weight_path


def load_full_checkpoint(
    checkpoint_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> dict[str, Any]:
    """Verify full checkpoint files and restore adapter weights, optimizer, scheduler, and RNG."""
    ckpt_dir = Path(checkpoint_dir)
    adapter_weight_path = _verify_checkpoint_files_present(ckpt_dir)

    json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    trainer_state = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))

    if adapter_weight_path.suffix == ".safetensors":
        adapter_state = _load_safetensors_file(adapter_weight_path)
    else:
        adapter_state = torch.load(adapter_weight_path, map_location="cpu", weights_only=True)

    if not isinstance(adapter_state, dict) or not adapter_state:
        raise ValueError(f"Checkpoint adapter weights are empty or invalid: {adapter_weight_path}")

    incompatible = model.load_state_dict(adapter_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint adapter weights contain unexpected keys for model: {incompatible.unexpected_keys}"
        )

    opt_state = torch.load(ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(opt_state)

    if scheduler is not None:
        sched_state = torch.load(ckpt_dir / "scheduler.pt", map_location="cpu", weights_only=True)
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)

    rng_payload = torch.load(ckpt_dir / "rng_state.pth", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng_payload["torch_rng_state"])
    random.setstate(rng_payload["python_rng_state"])
    if "cuda_rng_state_all" in rng_payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_payload["cuda_rng_state_all"])

    return dict(trainer_state)


def _validate_pretokenized_examples(examples: Sequence[Any]) -> list[TokenizedExample]:
    if not examples:
        raise ValueError("train_examples must not be empty")
    validated: list[TokenizedExample] = []
    for idx, item in enumerate(examples):
        if not isinstance(item, TokenizedExample):
            raise TypeError(
                f"SFT consumes ONLY pre-tokenized TokenizedExample instances; got {type(item).__name__} at index {idx}"
            )
        if item.truncated:
            raise ValueError(
                f"TokenizedExample {item.sample_id!r} at index {idx} is truncated; "
                "overlength samples must be dropped, never truncated"
            )
        if item.supervised_token_count <= 0 or all(lbl == -100 for lbl in item.labels):
            raise ValueError(
                f"TokenizedExample {item.sample_id!r} at index {idx} has zero supervised tokens"
            )
        validated.append(item)
    return validated


def _validate_sft_stage_config(config: RunConfig) -> None:
    if config.stage.stage != "sft":
        raise ValueError(f"Expected stage='sft', got {config.stage.stage!r}")
    if not config.stage.enabled:
        raise ValueError("SFT stage is disabled in StageConfig (enabled=False)")
    if config.stage.save_only_model:
        raise ValueError("SFT requires save_only_model=False for full resumable state")


def _verify_model_lora_safety(model: nn.Module) -> tuple[list[str], int, int]:
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable_names:
        raise LoRACoverageError("Model has zero trainable parameters")

    leaked_vision = [
        n for n in trainable_names if any(sub in n.lower() for sub in VISION_FORBIDDEN_SUBSTRINGS)
    ]
    if leaked_vision:
        raise LoRACoverageError(
            f"Forbidden vision/projector trainable parameters detected: {leaked_vision}"
        )

    deltanet_module_paths = [
        name
        for name, mod in model.named_modules()
        if name
        and not any(sub in name.lower() for sub in VISION_FORBIDDEN_SUBSTRINGS)
        and (
            name.rsplit(".", 1)[-1] in DELTANET_PROJECTION_NAMES
            or "linear_attn" in name.split(".")
        )
        and isinstance(mod, nn.Module)
    ]
    if deltanet_module_paths:
        deltanet_layers = extract_deltanet_layer_indices(deltanet_module_paths)
        report = verify_trainable_parameters(
            model, required_deltanet_layers=max(1, len(deltanet_layers))
        )
        return (
            discover_language_lora_targets(model) or report.trainable_param_names,
            report.trainable_param_count,
            report.total_param_count,
        )

    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return trainable_names, trainable_params, total_params


def _draw_deterministic_microbatch(
    examples: Sequence[TokenizedExample],
    sample_cursor: int,
    batch_size: int,
    seed: int,
) -> tuple[list[TokenizedExample], int]:
    n = len(examples)
    picked: list[TokenizedExample] = []
    cursor = sample_cursor
    for _ in range(batch_size):
        epoch = cursor // n
        pos_in_epoch = cursor % n
        order = list(range(n))
        random.Random(seed + epoch).shuffle(order)
        picked.append(examples[order[pos_in_epoch]])
        cursor += 1
    return picked, cursor


def _compute_causal_lm_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(**batch)
    if isinstance(outputs, Mapping) and outputs.get("loss") is not None:
        return outputs["loss"]
    loss_attr = getattr(outputs, "loss", None)
    if loss_attr is not None:
        return loss_attr

    logits = outputs["logits"] if isinstance(outputs, Mapping) else getattr(outputs, "logits", outputs)
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Model forward output must provide .loss or logits Tensor, got {type(outputs).__name__}")
    labels = batch["labels"]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def run_cpu_micro_sft(
    model: torch.nn.Module,
    examples: list[TokenizedExample],
    pad_token_id: int,
    config: RunConfig,
    work_dir: Path,
    total_steps: int,
    save_every_steps: int = 2,
    resume_from: Path | None = None,
    on_checkpoint_saved: Callable[[Path, int], None] | None = None,
    stop_at_step: int | None = None,
    dataset_manifest_sha256: str | None = None,
) -> SftRunResult:
    """Run a deterministic CPU PyTorch micro-SFT loop with full resumable state equivalence."""
    _validate_sft_stage_config(config)
    validated_examples = _validate_pretokenized_examples(examples)
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if save_every_steps <= 0:
        raise ValueError(f"save_every_steps must be > 0, got {save_every_steps}")

    target_end_step = total_steps if stop_at_step is None else stop_at_step
    if not 1 <= target_end_step <= total_steps:
        raise ValueError(
            f"stop_at_step must be within [1, {total_steps}], got {stop_at_step}"
        )

    matched_targets, trainable_count, total_count = _verify_model_lora_safety(model)
    collator = PreTokenizedSFTCollator(pad_token_id=pad_token_id)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.stage.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))

    work_path = Path(work_dir)
    checkpoints_root = work_path / "checkpoints"
    checkpoints_root.mkdir(parents=True, exist_ok=True)

    if resume_from is not None:
        resume_path = Path(resume_from)
        trainer_state = load_full_checkpoint(resume_path, model, optimizer, scheduler)
        start_step = int(trainer_state["global_step"])
        sample_cursor = int(trainer_state["sample_cursor"])
        tokens_trained = int(trainer_state.get("tokens_trained", 0))
        last_loss = float(trainer_state["last_loss"])
        last_lr = float(trainer_state["last_lr"])
        if start_step >= target_end_step:
            raise ValueError(
                f"Checkpoint {resume_path} already at global_step={start_step} >= target_end_step={target_end_step}"
            )
    else:
        torch.manual_seed(config.data.seed)
        random.seed(config.data.seed)
        start_step = 0
        sample_cursor = 0
        tokens_trained = 0
        last_loss = 0.0
        last_lr = float(scheduler.get_last_lr()[0])

    batch_size = config.stage.per_device_train_batch_size
    grad_accum = config.stage.gradient_accumulation_steps
    token_budget = _resolve_max_token_budget(config)
    stopped_by_token_budget = bool(
        token_budget is not None and tokens_trained >= token_budget
    )
    checkpoint_dirs: list[str] = []
    global_step = start_step

    if not stopped_by_token_budget:
        model.train()
        for step_num in range(start_step + 1, target_end_step + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                micro_examples, sample_cursor = _draw_deterministic_microbatch(
                    validated_examples, sample_cursor, batch_size, config.data.seed
                )
                batch = collator(micro_examples)
                tokens_trained += int(batch["attention_mask"].sum().item())
                loss = _compute_causal_lm_loss(model, batch)
                (loss / grad_accum).backward()
                step_loss += float(loss.detach().item()) / grad_accum

            optimizer.step()
            scheduler.step()
            global_step = step_num
            last_loss = step_loss
            last_lr = float(scheduler.get_last_lr()[0])

            budget_reached = token_budget is not None and tokens_trained >= token_budget
            if budget_reached:
                stopped_by_token_budget = True

            if (
                global_step % save_every_steps == 0
                or global_step == target_end_step
                or budget_reached
            ):
                ckpt_dir = checkpoints_root / f"checkpoint-{global_step}"
                adapter_state = {
                    name: param.detach().cpu().clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad
                }
                adapter_cfg = {
                    "peft_type": "LORA",
                    "r": config.stage.lora_r,
                    "lora_alpha": config.stage.lora_alpha,
                    "lora_dropout": config.stage.lora_dropout,
                    "target_modules": matched_targets,
                }
                trainer_state = {
                    "global_step": global_step,
                    "sample_cursor": sample_cursor,
                    "tokens_trained": tokens_trained,
                    "num_input_tokens_seen": tokens_trained,
                    "last_loss": last_loss,
                    "last_lr": last_lr,
                    "total_steps": total_steps,
                    "base_repo_id": config.model.repo_id,
                    "base_revision": config.model.revision,
                }
                save_full_checkpoint(
                    checkpoint_dir=ckpt_dir,
                    adapter_state=adapter_state,
                    adapter_config=adapter_cfg,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    trainer_state=trainer_state,
                    base_repo_id=config.model.repo_id,
                    base_revision=config.model.revision,
                )
                checkpoint_dirs.append(str(ckpt_dir))
                if on_checkpoint_saved is not None:
                    on_checkpoint_saved(ckpt_dir, global_step)

            if budget_reached:
                break

    manifest = build_run_manifest(
        run_id=config.stage.run_name,
        config=config,
        lora_target_modules_matched=matched_targets,
        trainable_param_count=trainable_count,
        total_param_count=total_count,
        verification_level="cpu_micro_test",
        dataset_manifest_sha256=dataset_manifest_sha256,
        tokens_trained=tokens_trained,
    )
    manifest_path = write_run_manifest(manifest, work_path / "run_manifest.json")

    return SftRunResult(
        run_id=config.stage.run_name,
        global_step=global_step,
        final_loss=last_loss,
        final_lr=last_lr,
        checkpoint_dirs=checkpoint_dirs,
        manifest_path=str(manifest_path),
        resumed_from=str(resume_from) if resume_from is not None else None,
        verification_level="cpu_micro_test",
        execution_mode="offline_fixture",
        tokens_trained=tokens_trained,
        stopped_by_token_budget=stopped_by_token_budget,
    )


def _resolve_max_token_budget(config: RunConfig) -> int | None:
    rules = config.stage.short_compare_rules
    if rules is not None and rules.max_token_budget > 0:
        return int(rules.max_token_budget)
    return None


def _read_prior_trainer_state(
    resume_from: Path | None,
    *,
    default_lr: float = 0.0,
) -> tuple[int, int, float, float, bool]:
    """Read `(prior_tokens, prior_step, prior_loss, prior_lr, has_num_input_tokens_seen)` from `trainer_state.json`."""
    if resume_from is None:
        return 0, 0, 0.0, default_lr, False
    state_path = Path(resume_from) / "trainer_state.json"
    if not state_path.is_file():
        return 0, 0, 0.0, default_lr, False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0, 0, 0.0, default_lr, False
    if not isinstance(state, Mapping):
        return 0, 0, 0.0, default_lr, False

    raw_seen = state.get("num_input_tokens_seen")
    has_num_input_tokens_seen = (
        isinstance(raw_seen, int) and not isinstance(raw_seen, bool) and raw_seen > 0
    )
    prior_tokens = 0
    for key in ("num_input_tokens_seen", "tokens_trained"):
        raw = state.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            prior_tokens = raw
            break

    raw_step = state.get("global_step")
    prior_step = (
        raw_step
        if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0
        else 0
    )

    prior_loss: float | None = None
    prior_lr: float | None = None
    log_history = state.get("log_history")
    if isinstance(log_history, Sequence):
        for entry in reversed(log_history):
            if not isinstance(entry, Mapping):
                continue
            if prior_loss is None:
                for loss_key in ("loss", "train_loss"):
                    entry_loss = entry.get(loss_key)
                    if isinstance(entry_loss, (int, float)) and not isinstance(entry_loss, bool):
                        prior_loss = float(entry_loss)
                        break
            if prior_lr is None:
                entry_lr = entry.get("learning_rate")
                if isinstance(entry_lr, (int, float)) and not isinstance(entry_lr, bool):
                    prior_lr = float(entry_lr)
            if prior_loss is not None and prior_lr is not None:
                break

    if prior_loss is None:
        for key in ("last_loss", "loss"):
            raw_loss = state.get(key)
            if isinstance(raw_loss, (int, float)) and not isinstance(raw_loss, bool):
                prior_loss = float(raw_loss)
                break
    if prior_lr is None:
        for key in ("last_lr", "learning_rate"):
            raw_lr = state.get(key)
            if isinstance(raw_lr, (int, float)) and not isinstance(raw_lr, bool):
                prior_lr = float(raw_lr)
                break

    return (
        prior_tokens,
        prior_step,
        prior_loss if prior_loss is not None else 0.0,
        prior_lr if prior_lr is not None else default_lr,
        has_num_input_tokens_seen,
    )


def _read_prior_tokens_trained(resume_from: Path | None) -> int:
    prior_tokens, _, _, _, _ = _read_prior_trainer_state(resume_from)
    return prior_tokens


def _ensure_checkpoint_tokens_recorded(ckpt_dir: Path, tokens_trained: int) -> None:
    """Ensure `trainer_state.json` records `num_input_tokens_seen` cleanly when saved."""
    state_path = ckpt_dir / "trainer_state.json"
    if not state_path.is_file():
        return
    raw_state = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(raw_state, dict):
        return
    existing = raw_state.get("num_input_tokens_seen")
    existing_valid = (
        isinstance(existing, int) and not isinstance(existing, bool) and existing >= 0
    )
    if not existing_valid or existing < tokens_trained:
        raw_state["num_input_tokens_seen"] = int(tokens_trained)
        _write_json_file(state_path, raw_state)


class _TokenCountingCollator:
    """Collator wrapper accumulating non-padding input tokens per collated batch."""

    def __init__(self, inner: PreTokenizedSFTCollator) -> None:
        self._inner = inner
        self.pad_token_id = inner.pad_token_id
        self.tokens_seen = 0

    def __call__(
        self, features: Sequence[TokenizedExample | Mapping[str, Sequence[int]]]
    ) -> dict[str, Any]:
        batch = self._inner(features)
        attn = batch.get("attention_mask")
        if isinstance(attn, torch.Tensor):
            self.tokens_seen += int(attn.sum().item())
        return batch


def _unwrap_backend(backend: Any) -> Any:
    """Unwrap cached backend adapters to inspect the underlying TrainingBackend type."""
    current = backend
    for _ in range(4):
        inner = getattr(current, "unwrapped_backend", None)
        if inner is None or inner is current:
            break
        current = inner
    return current


class _PreTokenizedTorchDataset(torch.utils.data.Dataset[dict[str, list[int]]]):
    """Lightweight dataset exposing pre-tokenized input_ids/attention_mask/labels verbatim."""

    def __init__(self, examples: Sequence[TokenizedExample]) -> None:
        self._records = [
            {
                "input_ids": list(ex.input_ids),
                "attention_mask": list(ex.attention_mask),
                "labels": list(ex.labels),
            }
            for ex in examples
        ]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self._records[idx]


def _build_pretokenized_sft_dataset(examples: Sequence[TokenizedExample]) -> Any:
    """Build a HuggingFace `datasets.Dataset` (required by trl.SFTTrainer) or torch fallback."""
    transformers_mod = sys.modules.get("transformers")
    if transformers_mod is not None and not hasattr(transformers_mod, "PreTrainedTokenizerBase"):
        return _PreTokenizedTorchDataset(examples)
    records = [
        {
            "input_ids": list(ex.input_ids),
            "attention_mask": list(ex.attention_mask),
            "labels": list(ex.labels),
        }
        for ex in examples
    ]
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
    except ImportError:
        return _PreTokenizedTorchDataset(examples)
    return Dataset.from_list(records)


def run_sft(
    config: RunConfig,
    train_examples: list[TokenizedExample],
    eval_examples: list[TokenizedExample],
    work_dir: Path,
    pad_token_id: int,
    resume_from: Path | None = None,
    on_checkpoint_saved: Callable[[Path, int], None] | None = None,
    backend: TrainingBackend | None = None,
    dataset_manifest_sha256: str | None = None,
    stop_at_step: int | None = None,
) -> SftRunResult:
    """Execute resumable SFT via TRL SFTTrainer using ONLY pre-tokenized examples + collator."""
    _validate_sft_stage_config(config)
    validated_train = _validate_pretokenized_examples(train_examples)
    validated_eval = _validate_pretokenized_examples(eval_examples) if eval_examples else []

    if resume_from is not None:
        _verify_checkpoint_files_present(Path(resume_from))

    active_backend = backend if backend is not None else get_backend(config.model.backend)
    raw_model, processor_or_tokenizer = active_backend.load_model_and_tokenizer(config)
    text_tokenizer = extract_text_tokenizer(processor_or_tokenizer)
    peft_model, matched_targets, param_report = active_backend.apply_lora(raw_model, config)

    if param_report.vision_trainable_params:
        raise LoRACoverageError(
            f"Refusing training with leaked vision LoRA params: {param_report.vision_trainable_params}"
        )
    if not param_report.deltanet_layers_covered:
        raise LoRACoverageError("Refusing training with zero covered DeltaNet layers")

    try:
        from transformers import TrainerCallback  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "TRL/Transformers training dependencies are not installed locally; "
            "run on Colab [train] environment or use run_cpu_micro_sft for local CPU tests."
        ) from exc

    if stop_at_step is not None and stop_at_step <= 0:
        raise ValueError(f"stop_at_step must be > 0, got {stop_at_step}")

    work_path = Path(work_dir)
    checkpoints_root = work_path / "checkpoints"
    checkpoints_root.mkdir(parents=True, exist_ok=True)
    collator = _TokenCountingCollator(PreTokenizedSFTCollator(pad_token_id=pad_token_id))
    token_budget = _resolve_max_token_budget(config)
    (
        prior_tokens,
        prior_step,
        prior_loss,
        prior_lr,
        prior_has_num_input_tokens_seen,
    ) = _read_prior_trainer_state(resume_from, default_lr=float(config.stage.learning_rate))

    base_backend = _unwrap_backend(active_backend)
    verification_level: Literal["colab_gpu_run", "mock_only"] = (
        "colab_gpu_run"
        if isinstance(base_backend, UnslothBackend) and torch.cuda.is_available()
        else "mock_only"
    )

    def _finalize_sft_result(
        *,
        global_step: int,
        final_loss: float,
        final_lr: float,
        checkpoint_dirs: list[str],
        tokens_trained: int,
        stopped_by_token_budget: bool,
    ) -> SftRunResult:
        manifest = build_run_manifest(
            run_id=config.stage.run_name,
            config=config,
            lora_target_modules_matched=matched_targets,
            trainable_param_count=param_report.trainable_param_count,
            total_param_count=param_report.total_param_count,
            verification_level=verification_level,
            dataset_manifest_sha256=dataset_manifest_sha256,
            tokens_trained=tokens_trained,
        )
        manifest_path = write_run_manifest(manifest, work_path / "run_manifest.json")
        return SftRunResult(
            run_id=config.stage.run_name,
            global_step=global_step,
            final_loss=final_loss,
            final_lr=final_lr,
            checkpoint_dirs=checkpoint_dirs,
            manifest_path=str(manifest_path),
            resumed_from=str(resume_from) if resume_from is not None else None,
            verification_level=verification_level,
            tokens_trained=tokens_trained,
            stopped_by_token_budget=stopped_by_token_budget,
        )

    if token_budget is not None and prior_tokens >= token_budget:
        return _finalize_sft_result(
            global_step=prior_step,
            final_loss=prior_loss,
            final_lr=prior_lr,
            checkpoint_dirs=[],
            tokens_trained=prior_tokens,
            stopped_by_token_budget=True,
        )

    saved_checkpoints: list[str] = []

    def _current_tokens_trained(state: Any) -> int:
        state_tokens = getattr(state, "num_input_tokens_seen", None)
        has_state_tokens = (
            isinstance(state_tokens, int)
            and not isinstance(state_tokens, bool)
            and state_tokens > 0
        )
        if resume_from is not None:
            if has_state_tokens:
                return (
                    state_tokens
                    if prior_has_num_input_tokens_seen
                    else prior_tokens + state_tokens
                )
            # Resumed runs fast-forward via skip_first_batches, which can collate skipped
            # batches; never fall back to collator.tokens_seen when resume_from is set.
            return prior_tokens
        if has_state_tokens:
            return state_tokens
        return collator.tokens_seen

    class _PostCheckpointCallback(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del args, kwargs
            step = int(state.global_step)
            ckpt_dir = checkpoints_root / f"checkpoint-{step}"
            _verify_checkpoint_files_present(ckpt_dir)
            _ensure_checkpoint_tokens_recorded(ckpt_dir, _current_tokens_trained(state))
            saved_checkpoints.append(str(ckpt_dir))
            if on_checkpoint_saved is not None:
                on_checkpoint_saved(ckpt_dir, step)
            return control

    sft_config = SFTConfig(
        output_dir=str(checkpoints_root),
        per_device_train_batch_size=config.stage.per_device_train_batch_size,
        gradient_accumulation_steps=config.stage.gradient_accumulation_steps,
        learning_rate=config.stage.learning_rate,
        num_train_epochs=config.stage.num_train_epochs,
        max_steps=config.stage.max_steps,
        save_strategy="steps",
        save_steps=config.stage.save_steps,
        save_only_model=False,
        remove_unused_columns=False,
        max_length=config.stage.max_seq_length,
        dataset_kwargs={"skip_prepare_dataset": True},
        bf16=(config.hardware.precision == "bf16" and torch.cuda.is_available()),
        dataloader_pin_memory=torch.cuda.is_available(),
        include_num_input_tokens_seen="non_padding",
        seed=config.data.seed,
        logging_steps=1,
        report_to="none",
    )

    callbacks: list[Any] = [_PostCheckpointCallback()]
    budget_callback: Any | None = None
    if token_budget is not None:

        class _TokenBudgetStoppingCallback(TrainerCallback):
            def __init__(self) -> None:
                self.stopped = False

            def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                del args, kwargs
                if _current_tokens_trained(state) >= token_budget:
                    self.stopped = True
                    control.should_training_stop = True
                return control

            def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                del args, kwargs
                if _current_tokens_trained(state) >= token_budget:
                    self.stopped = True
                    control.should_save = True
                    control.should_training_stop = True
                return control

        budget_callback = _TokenBudgetStoppingCallback()
        callbacks.append(budget_callback)

    if stop_at_step is not None:

        class _StopAtStepCallback(TrainerCallback):
            def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                del args, kwargs
                if int(state.global_step) >= stop_at_step:
                    control.should_save = True
                    control.should_training_stop = True
                return control

        callbacks.append(_StopAtStepCallback())

    trainer_kwargs: dict[str, Any] = {
        "model": peft_model,
        "args": sft_config,
        "train_dataset": _build_pretokenized_sft_dataset(validated_train),
        "data_collator": collator,
        "processing_class": text_tokenizer,
        "callbacks": callbacks,
    }
    if validated_eval:
        trainer_kwargs["eval_dataset"] = _build_pretokenized_sft_dataset(validated_eval)

    trainer = SFTTrainer(**trainer_kwargs)
    train_output = trainer.train(
        resume_from_checkpoint=str(resume_from) if resume_from is not None else None
    )

    final_step = int(getattr(train_output, "global_step", 0))
    final_loss = float(getattr(train_output, "training_loss", 0.0))
    final_lr = float(config.stage.learning_rate)
    trainer_state_obj = getattr(trainer, "state", None)
    tokens_trained = _current_tokens_trained(trainer_state_obj)
    stopped_by_token_budget = bool(
        budget_callback is not None and budget_callback.stopped
    )
    log_history = getattr(trainer_state_obj, "log_history", None)
    if isinstance(log_history, Sequence):
        for entry in reversed(log_history):
            if isinstance(entry, Mapping) and "learning_rate" in entry:
                final_lr = float(entry["learning_rate"])
                break

    return _finalize_sft_result(
        global_step=final_step,
        final_loss=final_loss,
        final_lr=final_lr,
        checkpoint_dirs=saved_checkpoints,
        tokens_trained=tokens_trained,
        stopped_by_token_budget=stopped_by_token_budget,
    )
