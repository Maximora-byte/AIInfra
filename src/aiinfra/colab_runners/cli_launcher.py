"""Official google-colab-cli v0.8.0 single-shot command builder (no aggressive 503 retry spam)."""

from __future__ import annotations

import re
from pathlib import Path

from aiinfra.config_schema import IMMUTABLE_SHA_RE, ColabTrainPinsConfig, load_yaml_model

DEFAULT_MAX_RETRIES = 0
_IMMUTABLE_SHA_PATTERN = re.compile(IMMUTABLE_SHA_RE)
SUPPORTED_COLAB_GPUS: tuple[str, ...] = ("T4", "L4", "G4", "H100", "A100")
_FORBIDDEN_CPU_INSTALL_TOKENS: tuple[str, ...] = (
    "pytorch" "-cpu",
    "download.pytorch.org/" "whl/cpu",
    "+cpu",
    "--extra" " dev",
    "--extra=" "dev",
)


def load_colab_pip_install_specs(pins_path: Path) -> list[str]:
    """Load Colab CUDA pip specs from `pins_path`, blocking any CPU-PyTorch references."""
    resolved = Path(pins_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Colab pins YAML not found: {resolved}")
    raw_text = resolved.read_text(encoding="utf-8")
    lowered_raw = raw_text.lower()
    for token in _FORBIDDEN_CPU_INSTALL_TOKENS:
        if token in lowered_raw:
            raise ValueError(
                f"Colab pins file {resolved} contains forbidden CPU-torch token {token!r}"
            )
    pins_cfg = load_yaml_model(resolved, ColabTrainPinsConfig)
    specs: list[str] = []
    for pkg, spec in pins_cfg.packages.items():
        combined = f"{pkg}{spec}"
        lowered = combined.lower()
        for token in _FORBIDDEN_CPU_INSTALL_TOKENS:
            if token in lowered:
                raise ValueError(
                    f"Colab package pin {combined!r} contains forbidden CPU-torch token {token!r}"
                )
        specs.append(combined)
    return specs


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


def _validate_git_bootstrap_args(
    repo_url: str | None,
    git_commit: str | None,
    work_dir: str,
) -> tuple[str | None, str | None, str]:
    if (repo_url is None) != (git_commit is None):
        raise ValueError("repo_url and git_commit must be provided together")
    if not isinstance(work_dir, str) or not work_dir.strip():
        raise ValueError("work_dir must be a non-empty string")
    clean_work_dir = work_dir.strip()
    if repo_url is None and git_commit is None:
        return None, None, clean_work_dir
    if not isinstance(repo_url, str) or not repo_url.strip():
        raise ValueError("repo_url must be a non-empty string")
    if not isinstance(git_commit, str) or _IMMUTABLE_SHA_PATTERN.fullmatch(git_commit) is None:
        raise ValueError(
            f"git_commit must be an immutable lowercase hex SHA matching {IMMUTABLE_SHA_RE}; "
            f"got {git_commit!r}"
        )
    return repo_url.strip(), git_commit, clean_work_dir


def build_remote_exec_stdin(
    remote_python_cmd: str,
    *,
    repo_url: str | None = None,
    git_commit: str | None = None,
    work_dir: str = "/content/work",
) -> str:
    """Build Python runner script piped to `colab exec` when launching a CLI command string."""
    if not isinstance(remote_python_cmd, str) or not remote_python_cmd.strip():
        raise ValueError("remote_python_cmd must be a non-empty string")
    clean_repo, clean_commit, _ = _validate_git_bootstrap_args(
        repo_url, git_commit, work_dir
    )
    if clean_repo is None or clean_commit is None:
        return (
            "import os, shlex, subprocess\n"
            "cmd = shlex.split(os.environ['AIINFRA_CMD'])\n"
            "subprocess.run(cmd, check=True)\n"
        )
    return (
        "import base64, os, re, shlex, subprocess, sys\n"
        "from pathlib import Path\n"
        "repo_url = os.environ['AIINFRA_REPO_URL'].strip()\n"
        "git_commit = os.environ['AIINFRA_GIT_COMMIT'].strip()\n"
        "work_dir = Path(os.environ.get('AIINFRA_WORK_DIR', '/content/work').strip())\n"
        f"if not re.fullmatch({IMMUTABLE_SHA_RE!r}, git_commit):\n"
        "    raise ValueError(f'AIINFRA_GIT_COMMIT must be an immutable lowercase hex SHA; got {git_commit!r}')\n"
        "github_token = os.environ.get('GITHUB_TOKEN', '').strip()\n"
        "if not github_token:\n"
        "    try:\n"
        "        from google.colab import userdata\n"
        "        github_token = (userdata.get('GITHUB_TOKEN') or '').strip()\n"
        "    except Exception:\n"
        "        github_token = ''\n"
        "git_auth_args = []\n"
        "if github_token and repo_url.startswith('https://github.com/'):\n"
        "    basic_b64 = base64.b64encode(f'x-access-token:{github_token}'.encode('utf-8')).decode('ascii')\n"
        "    git_auth_args = ['-c', f'http.https://github.com/.extraheader=AUTHORIZATION: basic {basic_b64}']\n"
        "repo_dir = work_dir / 'AIInfra'\n"
        "repo_dir.parent.mkdir(parents=True, exist_ok=True)\n"
        "if not (repo_dir / '.git').exists():\n"
        "    if repo_dir.exists() and any(repo_dir.iterdir()):\n"
        "        raise RuntimeError(f'Destination {repo_dir} exists and is non-empty without .git')\n"
        "    subprocess.run(['git', *git_auth_args, 'clone', '--no-checkout', repo_url, str(repo_dir)], check=True)\n"
        "else:\n"
        "    origin_url = subprocess.check_output(['git', '-C', str(repo_dir), 'remote', 'get-url', 'origin'], text=True).strip()\n"
        "    if origin_url != repo_url:\n"
        "        raise RuntimeError(f'Origin mismatch in {repo_dir}: {origin_url!r} != {repo_url!r}')\n"
        "    pre_dirty = subprocess.check_output(['git', '-C', str(repo_dir), 'status', '--porcelain'], text=True).strip()\n"
        "    if pre_dirty:\n"
        "        raise RuntimeError(f'Dirty working tree in {repo_dir}: {pre_dirty}')\n"
        "    subprocess.run(['git', *git_auth_args, '-C', str(repo_dir), 'fetch', '--prune', '--tags', 'origin'], check=True)\n"
        "has_commit = subprocess.run(['git', '-C', str(repo_dir), 'cat-file', '-e', f'{git_commit}^{{commit}}'], check=False)\n"
        "if has_commit.returncode != 0:\n"
        "    subprocess.run(['git', *git_auth_args, '-C', str(repo_dir), 'fetch', 'origin', git_commit], check=True)\n"
        "target_sha = subprocess.check_output(['git', '-C', str(repo_dir), 'rev-parse', '--verify', f'{git_commit}^{{commit}}'], text=True).strip()\n"
        "if not target_sha.startswith(git_commit):\n"
        "    raise RuntimeError(f'Resolved commit {target_sha!r} does not match {git_commit!r}')\n"
        "subprocess.run(['git', '-C', str(repo_dir), 'checkout', '--detach', target_sha], check=True)\n"
        "head_sha = subprocess.check_output(['git', '-C', str(repo_dir), 'rev-parse', 'HEAD'], text=True).strip()\n"
        "if head_sha != target_sha:\n"
        "    raise RuntimeError(f'HEAD mismatch: expected {target_sha}, got {head_sha}')\n"
        "dirty = subprocess.check_output(['git', '-C', str(repo_dir), 'status', '--porcelain'], text=True).strip()\n"
        "if dirty:\n"
        "    raise RuntimeError(f'Repository working tree is dirty after checkout: {dirty}')\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', str(repo_dir)], check=True)\n"
        "os.chdir(str(repo_dir))\n"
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
    pins_path: Path | None = None,
    repo_url: str | None = None,
    git_commit: str | None = None,
    work_dir: str = "/content/work",
) -> list[list[str]]:
    """Build single-shot `colab new` -> `colab drivemount` -> optional `colab install` -> `colab exec` commands (max_retries=0).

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

    clean_repo, clean_commit, clean_work_dir = _validate_git_bootstrap_args(
        repo_url, git_commit, work_dir
    )

    normalized_gpu = normalize_colab_gpu(gpu)
    clean_bin = colab_bin.strip()
    clean_session = session.strip()
    clean_mount = drive_mount_path.strip()
    clean_remote = remote_python_cmd.strip()

    new_cmd = [clean_bin, "new", "--gpu", normalized_gpu, "-s", clean_session]
    if high_mem:
        new_cmd.append("--high-mem")

    mount_cmd = [clean_bin, "drivemount", "-s", clean_session, clean_mount]

    commands: list[list[str]] = [new_cmd, mount_cmd]
    if pins_path is not None:
        pinned_specs = load_colab_pip_install_specs(pins_path)
        commands.append([clean_bin, "install", "-s", clean_session, *pinned_specs])

    env_flags: list[str] = []
    if clean_repo is not None and clean_commit is not None:
        env_flags.extend(
            [
                "--env",
                f"AIINFRA_REPO_URL={clean_repo}",
                "--env",
                f"AIINFRA_GIT_COMMIT={clean_commit}",
                "--env",
                f"AIINFRA_WORK_DIR={clean_work_dir}",
            ]
        )

    if clean_remote.endswith((".py", ".ipynb")):
        exec_cmd = [
            clean_bin,
            "exec",
            "-s",
            clean_session,
            "--timeout",
            "0",
            *env_flags,
            "-f",
            clean_remote,
        ]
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
            *env_flags,
        ]

    commands.append(exec_cmd)
    return commands
