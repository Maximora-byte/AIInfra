"""Official google-colab-cli v0.8.0 single-shot command builder (no aggressive 503 retry spam)."""

from __future__ import annotations

DEFAULT_MAX_RETRIES = 0
SUPPORTED_COLAB_GPUS: tuple[str, ...] = ("T4", "L4", "G4", "H100", "A100")


def normalize_colab_gpu(gpu: str) -> str:
    """Normalize hardware profile GPU names (e.g. `A100-80GB`) to official `colab new --gpu` flags."""
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError("gpu must be a non-empty string")
    cleaned = gpu.strip().upper()
    if cleaned in SUPPORTED_COLAB_GPUS:
        return cleaned
    if cleaned.startswith("A100"):
        return "A100"
    raise ValueError(
        f"Unsupported Colab CLI GPU {gpu!r}; expected one of {SUPPORTED_COLAB_GPUS} "
        "(explicit validation avoids colab-cli silent fallback to A100)"
    )


def build_remote_exec_stdin(remote_python_cmd: str) -> str:
    """Build Python runner script piped to `colab exec` when launching a CLI command string."""
    if not isinstance(remote_python_cmd, str) or not remote_python_cmd.strip():
        raise ValueError("remote_python_cmd must be a non-empty string")
    return (
        "import os, shlex, subprocess\n"
        "cmd = shlex.split(os.environ['AIINFRA_CMD'])\n"
        "subprocess.run(cmd, check=True)\n"
    )


def build_colab_cli_commands(
    gpu: str,
    session: str,
    drive_mount_path: str,
    remote_python_cmd: str,
    colab_bin: str = "colab",
    high_mem: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[list[str]]:
    """Build single-shot `colab new` -> `colab drivemount` -> `colab exec` commands (max_retries=0).

    Note:
        `google-colab-cli v0.8.0` uses single-shot allocation (`max_retries=0`). Aggressive 503 retry
        loops are intentionally forbidden; on `503 Service Unavailable`, switch to the thin Web
        Notebook (`notebooks/colab_runner.ipynb`) instead of spamming allocation endpoints.
    """
    if max_retries != DEFAULT_MAX_RETRIES:
        raise ValueError(
            f"Aggressive retry loops are forbidden (max_retries={max_retries}); "
            "google-colab-cli must use single-shot `new` (max_retries=0). "
            "If Colab returns 503 Service Unavailable, use notebooks/colab_runner.ipynb."
        )

    for label, value in (
        ("session", session),
        ("drive_mount_path", drive_mount_path),
        ("remote_python_cmd", remote_python_cmd),
        ("colab_bin", colab_bin),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string")

    normalized_gpu = normalize_colab_gpu(gpu)
    clean_bin = colab_bin.strip()
    clean_session = session.strip()
    clean_mount = drive_mount_path.strip()
    clean_remote = remote_python_cmd.strip()

    new_cmd = [clean_bin, "new", "--gpu", normalized_gpu, "-s", clean_session]
    if high_mem:
        new_cmd.append("--high-mem")

    mount_cmd = [clean_bin, "drivemount", "-s", clean_session, clean_mount]

    if clean_remote.endswith((".py", ".ipynb")):
        exec_cmd = [clean_bin, "exec", "-s", clean_session, "--timeout", "0", "-f", clean_remote]
    else:
        exec_cmd = [
            clean_bin,
            "exec",
            "-s",
            clean_session,
            "--timeout",
            "0",
            "--env",
            f"AIINFRA_CMD={clean_remote}",
        ]

    return [new_cmd, mount_cmd, exec_cmd]
