"""Training backends, run manifest, resumable SFT, and honest DPO/GRPO skeletons."""

from aiinfra.training.backends import (
    ATTENTION_PROJECTION_NAMES,
    DELTANET_PROJECTION_NAMES,
    EMBED_HEAD_SKIP_SUBSTRINGS,
    MLP_PROJECTION_NAMES,
    VISION_FORBIDDEN_SUBSTRINGS,
    HuggingFaceBackend,
    LoRACoverageError,
    TrainableParamReport,
    TrainingBackend,
    UnslothBackend,
    build_language_lora_target_regex,
    discover_language_lora_targets,
    get_backend,
    verify_trainable_parameters,
)
from aiinfra.training.dpo import run_dpo
from aiinfra.training.grpo import (
    CompositeCodeSecurityReward,
    RewardResult,
    VerifiableRewardFn,
    run_grpo,
)
from aiinfra.training.manifest import RunManifest, build_run_manifest, write_run_manifest
from aiinfra.training.sft import (
    ADAPTER_WEIGHT_CANDIDATES,
    REQUIRED_CHECKPOINT_FILES,
    SftRunResult,
    load_full_checkpoint,
    run_cpu_micro_sft,
    run_sft,
    save_full_checkpoint,
)

__all__ = [
    "ADAPTER_WEIGHT_CANDIDATES",
    "ATTENTION_PROJECTION_NAMES",
    "CompositeCodeSecurityReward",
    "DELTANET_PROJECTION_NAMES",
    "EMBED_HEAD_SKIP_SUBSTRINGS",
    "HuggingFaceBackend",
    "LoRACoverageError",
    "MLP_PROJECTION_NAMES",
    "REQUIRED_CHECKPOINT_FILES",
    "RewardResult",
    "RunManifest",
    "SftRunResult",
    "TrainableParamReport",
    "TrainingBackend",
    "UnslothBackend",
    "VISION_FORBIDDEN_SUBSTRINGS",
    "VerifiableRewardFn",
    "build_language_lora_target_regex",
    "build_run_manifest",
    "discover_language_lora_targets",
    "get_backend",
    "load_full_checkpoint",
    "run_cpu_micro_sft",
    "run_dpo",
    "run_grpo",
    "run_sft",
    "save_full_checkpoint",
    "verify_trainable_parameters",
    "write_run_manifest",
]
