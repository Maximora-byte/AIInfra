"""Language-only LoRA target discovery, trainable parameter verification, and training backends."""

from __future__ import annotations

import re
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn
from pydantic import BaseModel

from aiinfra.config_schema import RunConfig

VISION_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ("visual", "vision", "merger", "mm_projector")
EMBED_HEAD_SKIP_SUBSTRINGS: tuple[str, ...] = ("embed_tokens", "lm_head")
DELTANET_PROJECTION_NAMES: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "ba_proj",
    "out_proj",
)
ATTENTION_PROJECTION_NAMES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJECTION_NAMES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

_ALLOWED_LANGUAGE_PROJECTIONS: frozenset[str] = frozenset(
    DELTANET_PROJECTION_NAMES + ATTENTION_PROJECTION_NAMES + MLP_PROJECTION_NAMES
)
_DELTANET_SET: frozenset[str] = frozenset(DELTANET_PROJECTION_NAMES)
_ATTENTION_SET: frozenset[str] = frozenset(ATTENTION_PROJECTION_NAMES)
_MLP_SET: frozenset[str] = frozenset(MLP_PROJECTION_NAMES)
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class LoRACoverageError(RuntimeError):
    """Raised when LoRA leaks onto vision/projector modules or misses DeltaNet coverage."""


class TrainableParamReport(BaseModel):
    """Summary of actual trainable parameters verified via `model.named_parameters()`."""

    trainable_param_count: int
    total_param_count: int
    trainable_param_names: list[str]
    vision_trainable_params: list[str]
    deltanet_layers_covered: list[int]
    attention_layers_covered: list[int]
    mlp_layers_covered: list[int]


def _contains_forbidden_substring(name: str, forbidden: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any(sub in lowered for sub in forbidden)


def _is_linear_projection_module(module: Any) -> bool:
    return isinstance(module, nn.Linear) or type(module).__name__ in {"Linear4bit", "Linear8bitLt"}


def discover_language_lora_targets(model: Any) -> list[str]:
    """Discover sorted full-path language-subtree Linear modules (never `'all-linear'`)."""
    named_modules_fn = getattr(model, "named_modules", None)
    if not callable(named_modules_fn):
        raise TypeError(f"Expected a PyTorch module with named_modules(), got {type(model).__name__}")

    targets: list[str] = []
    for name, module in named_modules_fn():
        if not name or not _is_linear_projection_module(module):
            continue
        if _contains_forbidden_substring(name, VISION_FORBIDDEN_SUBSTRINGS):
            continue
        if _contains_forbidden_substring(name, EMBED_HEAD_SKIP_SUBSTRINGS):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _ALLOWED_LANGUAGE_PROJECTIONS:
            targets.append(name)

    return sorted(set(targets))


def build_language_lora_target_regex(discovered_targets: list[str]) -> str:
    """Build a strict anchored regex matching ONLY discovered language-subtree module paths."""
    if not discovered_targets:
        raise ValueError("discovered_targets must not be empty")

    cleaned: list[str] = []
    for target in discovered_targets:
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Invalid target module path: {target!r}")
        if target.strip() == "all-linear":
            raise ValueError("Refusing 'all-linear' target; explicit language paths are required")
        if _contains_forbidden_substring(target, VISION_FORBIDDEN_SUBSTRINGS):
            raise ValueError(f"Forbidden vision/projector target in regex list: {target!r}")
        if _contains_forbidden_substring(target, EMBED_HEAD_SKIP_SUBSTRINGS):
            raise ValueError(f"Forbidden embed/lm_head target in regex list: {target!r}")
        cleaned.append(target)

    unique_sorted = sorted(set(cleaned))
    escaped = "|".join(re.escape(target) for target in unique_sorted)
    return f"^(?:{escaped})$"


def extract_deltanet_layer_indices(module_paths: list[str]) -> list[int]:
    """Extract sorted layer indices for discovered DeltaNet projection paths."""
    indices: set[int] = set()
    for path in module_paths:
        if _contains_forbidden_substring(path, VISION_FORBIDDEN_SUBSTRINGS):
            continue
        leaf = path.rsplit(".", 1)[-1]
        if leaf in _DELTANET_SET or "linear_attn" in path.split("."):
            match = _LAYER_INDEX_RE.search(path)
            if match is not None:
                indices.add(int(match.group(1)))
    return sorted(indices)


def verify_trainable_parameters(
    model: Any, required_deltanet_layers: int = 1
) -> TrainableParamReport:
    """Inspect actual `requires_grad=True` parameters and reject vision leaks or missing DeltaNet."""
    if required_deltanet_layers < 0:
        raise ValueError(f"required_deltanet_layers must be >= 0, got {required_deltanet_layers}")

    named_params_fn = getattr(model, "named_parameters", None)
    if not callable(named_params_fn):
        raise TypeError(
            f"Expected a PyTorch module with named_parameters(), got {type(model).__name__}"
        )

    total_param_count = 0
    trainable_param_count = 0
    trainable_param_names: list[str] = []
    vision_trainable_params: list[str] = []
    deltanet_layers: set[int] = set()
    attention_layers: set[int] = set()
    mlp_layers: set[int] = set()

    for name, param in named_params_fn():
        numel = int(param.numel())
        total_param_count += numel
        if not bool(getattr(param, "requires_grad", False)):
            continue

        trainable_param_count += numel
        trainable_param_names.append(name)

        if _contains_forbidden_substring(name, VISION_FORBIDDEN_SUBSTRINGS):
            vision_trainable_params.append(name)
            continue

        match = _LAYER_INDEX_RE.search(name)
        if match is None:
            continue
        layer_idx = int(match.group(1))
        parts = set(name.split("."))
        lowered = name.lower()

        if (parts & _DELTANET_SET) or "linear_attn" in parts or "deltanet" in lowered:
            deltanet_layers.add(layer_idx)
        if (parts & _ATTENTION_SET) or "self_attn" in parts:
            attention_layers.add(layer_idx)
        if (parts & _MLP_SET) or "mlp" in parts:
            mlp_layers.add(layer_idx)

    report = TrainableParamReport(
        trainable_param_count=trainable_param_count,
        total_param_count=total_param_count,
        trainable_param_names=trainable_param_names,
        vision_trainable_params=vision_trainable_params,
        deltanet_layers_covered=sorted(deltanet_layers),
        attention_layers_covered=sorted(attention_layers),
        mlp_layers_covered=sorted(mlp_layers),
    )

    if report.vision_trainable_params:
        raise LoRACoverageError(
            "Vision/projector parameters must remain frozen, but trainable parameters were found: "
            f"{report.vision_trainable_params}"
        )
    if report.trainable_param_count == 0:
        raise LoRACoverageError("Model has zero trainable parameters (trainable_param_count == 0)")
    if len(report.deltanet_layers_covered) < required_deltanet_layers:
        raise LoRACoverageError(
            "Insufficient DeltaNet LoRA coverage: "
            f"covered layers {report.deltanet_layers_covered} (< required {required_deltanet_layers})"
        )
    return report


@runtime_checkable
class TrainingBackend(Protocol):
    """Protocol implemented by model-loading and LoRA-injection backends."""

    name: str

    def load_model_and_tokenizer(self, config: RunConfig) -> tuple[Any, Any]:
        """Load base model and tokenizer/processor using pinned revision and precision."""
        ...

    def apply_lora(
        self, model: Any, config: RunConfig
    ) -> tuple[Any, list[str], TrainableParamReport]:
        """Attach language-only LoRA adapters and verify actual trainable parameters."""
        ...


class UnslothBackend:
    """Primary Colab backend using Unsloth FastModel with strict language-subtree LoRA."""

    name: str = "unsloth"

    def load_model_and_tokenizer(self, config: RunConfig) -> tuple[Any, Any]:
        if config.stage.max_seq_length > config.hardware.max_seq_length_cap:
            raise ValueError(
                f"stage.max_seq_length ({config.stage.max_seq_length}) exceeds "
                f"hardware.max_seq_length_cap ({config.hardware.max_seq_length_cap})"
            )

        from unsloth import FastModel  # Lazy import so offline CPU environment never requires unsloth

        dtype = torch.bfloat16 if config.hardware.precision == "bf16" else None
        load_in_4bit = config.hardware.precision == "4bit"
        model, tokenizer = FastModel.from_pretrained(
            model_name=config.model.repo_id,
            revision=config.model.revision,
            max_seq_length=config.stage.max_seq_length,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
        )
        return model, tokenizer

    def build_peft_kwargs(self, model: Any, config: RunConfig) -> tuple[dict[str, Any], list[str]]:
        """Construct explicit Unsloth PEFT kwargs targeting language projections only."""
        discovered = discover_language_lora_targets(model)
        if not discovered:
            raise LoRACoverageError(
                "No language-subtree LoRA target modules discovered on model; "
                "refusing fallback to 'all-linear'"
            )
        target_regex = build_language_lora_target_regex(discovered)
        peft_kwargs: dict[str, Any] = {
            "r": config.stage.lora_r,
            "lora_alpha": config.stage.lora_alpha,
            "lora_dropout": config.stage.lora_dropout,
            "bias": "none",
            "finetune_vision_layers": False,
            "finetune_language_layers": True,
            "finetune_attention_modules": True,
            "finetune_mlp_modules": True,
            "target_modules": target_regex,
            "use_gradient_checkpointing": "unsloth",
            "random_state": config.data.seed,
        }
        return peft_kwargs, discovered

    def apply_lora(
        self, model: Any, config: RunConfig
    ) -> tuple[Any, list[str], TrainableParamReport]:
        from unsloth import FastModel  # Lazy import so offline CPU environment never requires unsloth

        peft_kwargs, discovered = self.build_peft_kwargs(model, config)
        peft_model = FastModel.get_peft_model(model, **peft_kwargs)

        discovered_deltanet = extract_deltanet_layer_indices(discovered)
        required_deltanet = max(1, len(discovered_deltanet))
        report = verify_trainable_parameters(peft_model, required_deltanet_layers=required_deltanet)
        return peft_model, discovered, report


class HuggingFaceBackend:
    """Explicitly unimplemented HuggingFace/PEFT v1 skeleton (never falls back silently)."""

    name: str = "hf"

    def load_model_and_tokenizer(self, config: RunConfig) -> tuple[Any, Any]:
        del config
        raise NotImplementedError(
            "HuggingFaceBackend real training is not implemented in v1; "
            "use backend='unsloth' or subclass/mock HuggingFaceBackend in tests."
        )

    def apply_lora(
        self, model: Any, config: RunConfig
    ) -> tuple[Any, list[str], TrainableParamReport]:
        del model, config
        raise NotImplementedError(
            "HuggingFaceBackend real LoRA injection is not implemented in v1; "
            "use backend='unsloth' or subclass/mock HuggingFaceBackend in tests."
        )


def get_backend(name: str) -> TrainingBackend:
    """Route configured backend name strictly without silent fallback."""
    if name == "unsloth":
        return UnslothBackend()
    if name == "hf":
        return HuggingFaceBackend()
    raise ValueError(f"Unknown training backend {name!r}; expected 'unsloth' or 'hf'")
