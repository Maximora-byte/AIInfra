"""Colab hardware/space guards, Git commit sync, Drive snapshot verification, and entry points."""

from aiinfra.colab_runners.cli_launcher import (
    DEFAULT_MAX_RETRIES,
    SUPPORTED_COLAB_GPUS,
    build_colab_cli_commands,
    build_remote_exec_stdin,
    load_colab_pip_install_specs,
    normalize_colab_gpu,
)
from aiinfra.colab_runners.drive_sync import (
    CHECKPOINT_META_FILENAME,
    FULL_MODEL_FORBIDDEN_PATTERNS,
    LATEST_VERIFIED_FILENAME,
    REQUIRED_TRAINER_STATE_FILES,
    CheckpointVerificationError,
    resolve_and_verify_checkpoint,
    sync_checkpoint_to_drive,
    verify_adapter_only_checkpoint,
)
from aiinfra.colab_runners.git_sync import GitSyncError, sync_git_repo
from aiinfra.colab_runners.hardware import (
    HardwareMismatchError,
    HardwareProbe,
    probe_hardware,
    validate_hardware_against_profile,
)
from aiinfra.colab_runners.notebook_gen import (
    build_colab_notebook_dict,
    generate_colab_notebook,
)

__all__ = [
    "CHECKPOINT_META_FILENAME",
    "CheckpointVerificationError",
    "DEFAULT_MAX_RETRIES",
    "FULL_MODEL_FORBIDDEN_PATTERNS",
    "GitSyncError",
    "HardwareMismatchError",
    "HardwareProbe",
    "LATEST_VERIFIED_FILENAME",
    "REQUIRED_TRAINER_STATE_FILES",
    "SUPPORTED_COLAB_GPUS",
    "build_colab_cli_commands",
    "build_colab_notebook_dict",
    "build_remote_exec_stdin",
    "generate_colab_notebook",
    "load_colab_pip_install_specs",
    "normalize_colab_gpu",
    "probe_hardware",
    "resolve_and_verify_checkpoint",
    "sync_checkpoint_to_drive",
    "sync_git_repo",
    "validate_hardware_against_profile",
    "verify_adapter_only_checkpoint",
]
