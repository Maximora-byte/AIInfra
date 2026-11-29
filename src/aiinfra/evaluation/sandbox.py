"""WSL2/local Docker sandbox executor for isolating untrusted evaluation code."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn

from pydantic import BaseModel

_CONTAINER_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_FORBIDDEN_ENV_EXACT: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HF_HUB_TOKEN",
        "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GEMINI_API_KEY",
        "COLAB_API_KEY",
        "COLAB_TOKEN",
        "WANDB_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }
)
_FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "OPENAI_",
    "ANTHROPIC_",
    "HF_",
    "HUGGINGFACE_",
    "GOOGLE_",
    "GCP_",
    "AWS_",
    "AZURE_",
    "GITHUB_",
    "GH_",
    "GEMINI_",
    "COLAB_",
    "WANDB_",
)
_FORBIDDEN_ENV_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
    "PRIVATE_KEY",
)

_HOST_SAFE_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "WINDIR",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "DOCKER_HOST",
    "DOCKER_CONFIG",
    "DOCKER_CONTEXT",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
)

_FORBIDDEN_PATH_FRAGMENTS: tuple[str, ...] = (
    "/content/drive",
    "/.ssh",
    "/.aws",
    "/.gnupg",
    "/.kube",
    "/.config/gcloud",
    "/.docker",
    "/etc/shadow",
    "/etc/passwd",
    "/.netrc",
)
_FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "credentials.json",
        "token.json",
        "service_account.json",
        "id_rsa",
        "id_ed25519",
    }
)


class SandboxSecurityError(RuntimeError):
    """Raised when sandbox isolation boundaries or security invariants are violated."""


class SandboxExecutionError(RuntimeError):
    """Raised when Docker execution infrastructure fails (missing binary, daemon offline)."""


class SandboxCommandResult(BaseModel):
    """Structured result of running a single command inside an isolated Docker container."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    container_cleaned: bool


def _is_sensitive_env_key(key: str) -> bool:
    upper = key.strip().upper()
    if upper in _FORBIDDEN_ENV_EXACT:
        return True
    if any(upper.startswith(prefix) for prefix in _FORBIDDEN_ENV_PREFIXES):
        return True
    return any(fragment in upper for fragment in _FORBIDDEN_ENV_SUBSTRINGS)


def _sanitized_host_env() -> dict[str, str]:
    clean: dict[str, str] = {}
    for key in _HOST_SAFE_ENV_ALLOWLIST:
        val = os.environ.get(key)
        if val is not None and not _is_sensitive_env_key(key):
            clean[key] = val
    return clean


def _validate_mount_path(workspace_dir: Path) -> Path:
    raw_candidates = [str(workspace_dir)]
    try:
        resolved = workspace_dir.resolve()
        raw_candidates.append(str(resolved))
    except OSError:
        resolved = workspace_dir

    for candidate in raw_candidates:
        normalized = candidate.replace("\\", "/").rstrip("/").lower()
        if not normalized or normalized == "/" or (len(normalized) == 2 and normalized[1] == ":"):
            raise SandboxSecurityError(
                f"Refusing to mount filesystem root into eval sandbox: {workspace_dir}"
            )
        for fragment in _FORBIDDEN_PATH_FRAGMENTS:
            if fragment in normalized:
                raise SandboxSecurityError(
                    f"Forbidden host/Drive path mount rejected ({fragment}): {workspace_dir}"
                )
        leaf = normalized.rsplit("/", 1)[-1]
        if leaf in _FORBIDDEN_FILENAMES:
            raise SandboxSecurityError(
                f"Forbidden secret file path rejected ({leaf}): {workspace_dir}"
            )
    return resolved


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


class DockerSandboxExecutor:
    """Executes untrusted evaluation commands strictly inside isolated Docker containers."""

    def __init__(
        self,
        image: str = "aiinfra-eval-sandbox:latest",
        memory_limit: str = "512m",
        cpu_limit: str = "1.0",
        timeout_seconds: float = 30.0,
        docker_bin: str = "docker",
    ) -> None:
        if not image.strip():
            raise ValueError("image must be non-empty")
        if not memory_limit.strip():
            raise ValueError("memory_limit must be non-empty")
        if not cpu_limit.strip():
            raise ValueError("cpu_limit must be non-empty")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be > 0")
        if not docker_bin.strip():
            raise ValueError("docker_bin must be non-empty")

        self.image = image
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.timeout_seconds = timeout_seconds
        self.docker_bin = docker_bin

    def build_docker_run_command(
        self,
        workspace_dir: Path,
        command: list[str],
        container_name: str,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        """Build hardened `docker run` CLI args enforcing network/user/fs/resource isolation."""
        if not command or not all(isinstance(part, str) and part != "" for part in command):
            raise ValueError("command must be a non-empty list of non-empty strings")
        if _CONTAINER_NAME_RE.fullmatch(container_name) is None:
            raise ValueError(f"Invalid container_name: {container_name!r}")

        resolved_ws = _validate_mount_path(Path(workspace_dir))

        env_args: list[str] = []
        if env:
            for key, val in sorted(env.items()):
                if _ENV_KEY_RE.fullmatch(key) is None:
                    raise SandboxSecurityError(f"Invalid container env var name: {key!r}")
                if _is_sensitive_env_key(key):
                    continue
                if "\n" in val or "\r" in val:
                    raise SandboxSecurityError(f"Newlines forbidden in env value for {key!r}")
                env_args.extend(["-e", f"{key}={val}"])

        return [
            self.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            "--user",
            "1000:1000",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--memory",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "-v",
            f"{resolved_ws}:/workspace:rw",
            "-w",
            "/workspace",
            *env_args,
            self.image,
            *command,
        ]

    def _cleanup_container(self, container_name: str, host_env: dict[str, str]) -> bool:
        """Force-remove a container by name and verify it is no longer present."""
        try:
            subprocess.run(
                [self.docker_bin, "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10.0,
                env=host_env,
                check=False,
            )
            inspect_proc = subprocess.run(
                [
                    self.docker_bin,
                    "ps",
                    "-a",
                    "-q",
                    "--filter",
                    f"name=^{container_name}$",
                ],
                capture_output=True,
                text=True,
                timeout=10.0,
                env=host_env,
                check=False,
            )
            return inspect_proc.returncode == 0 and not inspect_proc.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return False

    def run(
        self,
        workspace_dir: Path,
        command: list[str],
        env: dict[str, str] | None = None,
    ) -> SandboxCommandResult:
        """Execute `command` in an ephemeral isolated container with forced timeout cleanup."""
        ws_path = Path(workspace_dir)
        container_name = f"aiinfra-eval-{uuid.uuid4().hex[:12]}"
        docker_cmd = self.build_docker_run_command(
            workspace_dir=ws_path,
            command=command,
            container_name=container_name,
            env=env,
        )
        if not ws_path.exists() or not ws_path.is_dir():
            raise SandboxExecutionError(
                f"Sandbox workspace directory does not exist or is not a directory: {ws_path}"
            )

        host_env = _sanitized_host_env()
        started = time.monotonic()
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=host_env,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxExecutionError(
                f"Docker CLI '{self.docker_bin}' not found; cannot execute untrusted code safely."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            cleaned = self._cleanup_container(container_name, host_env)
            return SandboxCommandResult(
                exit_code=124,
                stdout=_coerce_text(exc.stdout),
                stderr=_coerce_text(exc.stderr),
                timed_out=True,
                duration_seconds=round(duration, 4),
                container_cleaned=cleaned,
            )

        duration = time.monotonic() - started
        if proc.returncode == 125:
            self._cleanup_container(container_name, host_env)
            raise SandboxExecutionError(
                f"Docker container failed to start (exit 125): {proc.stderr.strip()}"
            )

        return SandboxCommandResult(
            exit_code=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            duration_seconds=round(duration, 4),
            container_cleaned=True,
        )

    @contextmanager
    def ephemeral_workspace(
        self, files: dict[str, str] | None = None
    ) -> Iterator[Path]:
        """Provision a clean temporary task workspace and remove it unconditionally on exit."""
        temp_dir = Path(tempfile.mkdtemp(prefix="aiinfra-sandbox-ws-"))
        if os.name == "posix":
            os.chmod(temp_dir, 0o777)
        try:
            if files:
                for rel_path, content in files.items():
                    target = (temp_dir / rel_path).resolve()
                    if not target.is_relative_to(temp_dir.resolve()):
                        raise SandboxSecurityError(
                            f"Refusing path outside ephemeral workspace: {rel_path}"
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
            yield temp_dir
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def run_untrusted_code(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Explicitly block plain subprocess execution bypasses for untrusted code."""
        del args, kwargs
        raise SandboxSecurityError(
            "Plain subprocess execution of untrusted code is forbidden; "
            "execute inside DockerSandboxExecutor.run() with --network=none."
        )
